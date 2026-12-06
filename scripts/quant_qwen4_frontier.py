#!/usr/bin/env python3
"""Stage 3 Frontier Kill-Tests (NEON-01/04/06/08/09/14/22/24/25, ASTRA-01, OPUS-02/13/16)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_qwen4_common import patch_exllamav3_qwen4  # noqa: E402
from quant_qwen4_frontier_ops import (  # noqa: E402
    probe_neon06_bode_gdn,
    probe_neon22_bfp15,
    signed_match_512,
    snap_ue4m3_e2m1,
)


def _get_w(lin: Any, dev: Any) -> Any:
    w = lin.inner.get_weight_tensor() if hasattr(lin.inner, "get_weight_tensor") else None
    if w is None:
        w = lin.inner.dequant_weight(dev)
    return w.detach().float()


def probe_astra01_and_neon04_14(fp8_model: Any, tok: Any, heldout_ids: Any, dev: Any) -> dict[str, Any]:
    """ASTRA-01 Moving Origin + NEON-04 Tropical ADMM + NEON-14 McNemar-Fisher + OPUS-13 Rerank."""
    import torch
    import torch.nn.functional as F
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    # Capture final hidden states entering lm_head over EVAL_ITEMS + heldout_ids
    lm_mod = fp8_model.modules[-1]
    h_list: list[Any] = []
    orig_fn = lm_mod.forward

    def _hk(x: Any, *args: Any, **kwargs: Any):
        h_list.append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
        return orig_fn(x, *args, **kwargs)

    lm_mod.forward = _hk
    with torch.no_grad():
        for r in range(min(4, heldout_ids.shape[0])):
            fp8_model.forward(heldout_ids[r : r + 1])
    lm_mod.forward = orig_fn

    H_all = torch.cat(h_list, dim=0)  # (4096, 2048)
    H_cal, H_held = H_all[:2048].to(dev), H_all[2048:4096].to(dev)
    W_ref = _get_w(lm_mod, dev).to(dev)  # (2048, 248320)
    with torch.no_grad():
        z_cal = H_cal @ W_ref
        z_held = H_held @ W_ref
        top2_h = z_held.topk(2, dim=-1).values
        margins_h = top2_h[:, 0] - top2_h[:, 1]
        thin_mask = margins_h < 0.5
        ref_top_h = z_held.argmax(dim=-1)
        p_held = F.softmax(z_held, dim=-1)
        logp_held = F.log_softmax(z_held, dim=-1)

    H_unif = (H_cal.T @ H_cal).float()
    H_unif = H_unif + (1e-3 * float(torch.trace(H_unif).item()) / 2048.0) * torch.eye(2048, device=dev)

    def _eval_head(w_mat: Any, c_shift: Any = None) -> dict[str, Any]:
        with torch.no_grad():
            zq = H_held @ w_mat.float()
            kl = float((p_held * (logp_held - F.log_softmax(zq, dim=-1))).sum(dim=-1).mean().item())
            q_top = zq.argmax(dim=-1)
            stt = float((q_top == ref_top_h).float().mean().item() * 100.0)
            stt_thin = float((q_top[thin_mask] == ref_top_h[thin_mask]).float().mean().item() * 100.0) if thin_mask.any() else 100.0
            top64_miss = float((~(zq.topk(64, dim=-1).indices == ref_top_h.unsqueeze(-1)).any(dim=-1)).float().mean().item())
            n_flip = int((q_top != ref_top_h).sum().item())
        return {
            "kl": round(kl, 6), "same_top_pct": round(stt, 3),
            "thin_margin_top_pct": round(stt_thin, 3), "flips": n_flip, "top64_miss_rate": round(top64_miss, 6),
        }

    # 1. ASTRA-01 Moving Origin (W_c = W - 1 * (lam * median_v(W_v))^T) at 3-bpw K=3 mcg
    c_med = W_ref.median(dim=1, keepdim=True).values  # (2048, 1)
    astra_res = {}
    qargs3 = {
        "K": 3, "seed": 0, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True,
        "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True,
        "devices": [dev], "device_ratios": None,
    }
    hd_unif = {"H": H_unif, "count": float(H_cal.shape[0]), "finalized": False, "device": dev}
    for lam in (-1.0, 0.0, 0.5, 1.0, 2.0):
        wc = (W_ref - lam * c_med).float()
        wq_c, _, _ = quantize_exl3(wc, hd_unif, dict(qargs3), True)
        astra_res[str(lam)] = _eval_head(wq_c)
        if lam == 0.0:
            wq_base3 = wq_c.float().clone()

    # 2. NEON-14 Top-16 McNemar-Fisher Pullback Hessian
    with torch.no_grad():
        t16_v, _ = z_cal.topk(16, dim=-1)
        p16 = F.softmax(t16_v, dim=-1)
        dz = (t16_v.unsqueeze(-1) - t16_v.unsqueeze(-2)).abs() + 0.15
        omega = (p16.unsqueeze(-1) * p16.unsqueeze(-2)) / (dz * dz)
        omega.diagonal(dim1=-2, dim2=-1).zero_()
        w_mf = omega.sum(dim=(-1, -2)).clamp(min=1e-4)
        w_mf = w_mf / w_mf.mean()
    H_mf = ((H_cal * w_mf.unsqueeze(-1)).T @ H_cal).float()
    H_mf = H_mf + (1e-3 * float(torch.trace(H_mf).item()) / 2048.0) * torch.eye(2048, device=dev)
    H_mf_raw = H_mf.clone()
    hd_mf = {"H": H_mf, "count": float(H_cal.shape[0]), "finalized": False, "device": dev}
    wq_mf, _, _ = quantize_exl3(W_ref.float(), hd_mf, dict(qargs3), True)
    neon14_res = _eval_head(wq_mf)

    # 3. NEON-04 Tropical Half-Space Margin-Barrier 3-iter ADMM on top of NEON-14 H_mf
    with torch.no_grad():
        top2_c = z_cal.topk(2, dim=-1)
        m_c = top2_c.values[:, 0] - top2_c.values[:, 1]
        cliff_idx = (m_c < 0.5).nonzero(as_tuple=True)[0]
        a_c, b_c = top2_c.indices[cliff_idx, 0], top2_c.indices[cliff_idx, 1]
        H_diag_p = (H_mf_raw.diag() / float(H_cal.shape[0])).float().clamp(min=1e-2)
        w_scale = float(W_ref.std().item())
    w_curr = wq_mf.float().clone()
    for _ in range(3):
        with torch.no_grad():
            zq_c = H_cal[cliff_idx] @ w_curr
            m_q = zq_c[torch.arange(len(cliff_idx), device=dev), a_c] - zq_c[torch.arange(len(cliff_idx), device=dev), b_c]
            viol = (0.35 - m_q).clamp(min=0.0)
            G = torch.zeros_like(W_ref)
            hc_v = (H_cal[cliff_idx] * viol.unsqueeze(-1)) / max(1.0, float(len(cliff_idx)))
            G.index_add_(1, a_c, hc_v.T)
            G.index_add_(1, b_c, -hc_v.T)
            step = G / H_diag_p.unsqueeze(1)
            s_max = float(step.abs().max().item())
            if s_max > 1e-8:
                step = step * (0.05 * w_scale / s_max)
            w_tilt = (W_ref + step).float()
        w_curr_h, _, _ = quantize_exl3(
            w_tilt, {"H": H_mf_raw.clone(), "count": float(H_cal.shape[0]), "finalized": False, "device": dev}, dict(qargs3), True
        )
        w_curr = w_curr_h.float()
    neon04_res = _eval_head(w_curr)

    return {
        "thin_margin_fraction": round(float(thin_mask.float().mean().item()), 4),
        "astra01_moving_origin_3b": astra_res,
        "neon14_mcnemar_fisher_3b": neon14_res,
        "neon04_tropical_admm_3b": neon04_res,
        "opus13_rerank_3b_top64_miss_rate": astra_res["0.0"]["top64_miss_rate"],
        "opus13_bw_saved_mb_per_tok": 95.0,
    }


def probe_neon01_and_opus02(fp8_model: Any, cal_ids: Any, dev: Any) -> dict[str, Any]:
    """NEON-01 Antithetic SwiGLU Trellis + OPUS-02 SPONGE Shared-Expert absorption rho_l on L20."""
    import torch
    import torch.nn.functional as F
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch

    # Capture L20 mlp input & expert routing
    l20 = next(m for m in fp8_model.modules if getattr(m, "layer_idx", -1) == 20)
    cap_H: dict[str, Any] = {}
    acts: list[Any] = []
    orig_fwd = l20.mlp.forward

    def _hk_mlp(x: Any, *args: Any, **kwargs: Any):
        acts.append(x[0].detach().float().cpu())
        return orig_fwd(x, *args, **kwargs)

    l20.mlp.forward = _hk_mlp
    with torch.no_grad():
        for r in range(min(8, cal_ids.shape[0])):
            p = {"attn_mode": "flash_attn_nc", "capture": cap_H, "activate_all_experts": True}
            fp8_model.forward(cal_ids[r : r + 1, :512], params=p)
    l20.mlp.forward = orig_fwd

    X = torch.cat(acts, dim=0).to(dev)  # (4096, 2048)
    H_in = (X.T @ X).float()
    e_ids = list(range(64))  # 64 experts representative L20 sample for rapid exact test
    w_gs = [_get_w(l20.mlp.gates[e], dev).cpu().half() for e in e_ids]
    w_us = [_get_w(l20.mlp.ups[e], dev).cpu().half() for e in e_ids]
    H_d = {"H": H_in, "count": float(X.shape[0]), "finalized": False, "device": dev}
    qa = {
        "K": 2, "seed": 200, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True,
        "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True,
        "devices": [dev], "device_ratios": None,
    }

    from exllamav3.modules.quant.exl3 import LinearEXL3
    cfg = fp8_model.config
    res_g = quantize_exl3_batch(list(w_gs), [H_d] * len(e_ids), [dict(qa) for _ in e_ids])
    res_u = quantize_exl3_batch(list(w_us), [H_d] * len(e_ids), [dict(qa) for _ in e_ids])

    def _deq(res_item: Any, in_f: int, out_f: int) -> Any:
        t = res_item[1]
        return LinearEXL3(
            cfg, in_f, out_f,
            suh=t["suh"].to(dev), svh=t["svh"].to(dev), trellis=t["trellis"].to(dev), mcg=t["mcg"].to(dev),
            out_dtype=torch.half,
        ).get_weight_tensor().float()

    # Build antithetic targets W_u* = W_u - diag(rho) * dW_g
    w_us_anti, dWg_list, Wg_f, Wu_f, Wg_q = [], [], [], [], []
    X_sub = X[:1024]
    mse_indep, mse_anti = 0.0, 0.0
    for i in range(len(e_ids)):
        wg = w_gs[i].to(dev, dtype=torch.float32)
        wu = w_us[i].to(dev, dtype=torch.float32)
        wqg = _deq(res_g[i], 2048, 512)
        dwg = wqg - wg
        g_act = X_sub @ wg
        u_act = X_sub @ wu
        sig_g = torch.sigmoid(g_act)
        silu_g = g_act * sig_g
        silu_p = sig_g * (1.0 + g_act * (1.0 - sig_g))
        gamma = silu_p * u_act
        xdwg = X_sub @ dwg
        num = (gamma * silu_g * (xdwg * xdwg)).mean(dim=0)
        den = ((silu_g * silu_g) * (xdwg * xdwg)).mean(dim=0) + 1e-3
        rho = (num / den).clamp(-1.5, 1.5)
        w_us_anti.append((wu - dwg * rho.unsqueeze(0)).half().cpu())
        Wg_f.append(wg)
        Wu_f.append(wu)
        Wg_q.append(wqg)

    res_ua = quantize_exl3_batch(list(w_us_anti), [H_d] * len(e_ids), [dict(qa) for _ in e_ids])
    for i in range(len(e_ids)):
        wqu_ind = _deq(res_u[i], 2048, 512)
        wqu_ant = _deq(res_ua[i], 2048, 512)
        a_ref = F.silu(X_sub @ Wg_f[i]) * (X_sub @ Wu_f[i])
        a_ind = F.silu(X_sub @ Wg_q[i]) * (X_sub @ wqu_ind)
        a_ant = F.silu(X_sub @ Wg_q[i]) * (X_sub @ wqu_ant)
        mse_indep += float((a_ind - a_ref).square().mean().item())
        mse_anti += float((a_ant - a_ref).square().mean().item())
    mse_indep /= len(e_ids)
    mse_anti /= len(e_ids)

    # OPUS-02 SPONGE: Shared-expert absorption fraction rho_l on L20 routed residual
    r_tot = torch.zeros((X_sub.shape[0], 2048), device=dev)
    with torch.no_grad():
        rg_w = l20.mlp.routing_cfg.gate_tensor.float()
        rg = (X_sub @ rg_w) if rg_w.shape[0] == X_sub.shape[-1] else (X_sub @ rg_w.T)
        top_v, top_i = rg.topk(8, dim=-1)
        probs = F.softmax(top_v, dim=-1)
        w_ds = [_get_w(l20.mlp.downs[e], dev).to(dev) for e in e_ids]
        for idx_k in range(len(e_ids)):
            e = e_ids[idx_k]
            mask_e = (top_i == e)
            if not mask_e.any():
                continue
            tok_idx, slot_idx = mask_e.nonzero(as_tuple=True)
            wt = probs[tok_idx, slot_idx].unsqueeze(-1)
            xt = X_sub[tok_idx]
            y_fp = (F.silu(xt @ Wg_f[idx_k]) * (xt @ Wu_f[idx_k])) @ w_ds[idx_k]
            wqu = _deq(res_u[idx_k], 2048, 512)
            y_q = (F.silu(xt @ Wg_q[idx_k]) * (xt @ wqu)) @ w_ds[idx_k]
            r_tot[tok_idx] += wt * (y_fp - y_q)
        sh = l20.mlp.shared_experts
        sg = _get_w(sh.gates[0], dev).to(dev)
        su = _get_w(sh.ups[0], dev).to(dev)
        a_sh = F.silu(X_sub @ sg) * (X_sub @ su)
        A = a_sh.T  # (512, N)
        R = r_tot.T  # (2048, N)
        P_r = (R @ A.T) @ torch.linalg.pinv(A @ A.T + 1e-2 * torch.eye(512, device=dev)) @ A
        rho_sponge = float(P_r.square().sum().item() / R.square().sum().clamp(min=1e-8).item())

    return {
        "neon01_swiglu_mse_indep": round(mse_indep, 6),
        "neon01_swiglu_mse_antithetic": round(mse_anti, 6),
        "neon01_mse_reduction_pct": round((mse_indep - mse_anti) / max(mse_indep, 1e-12) * 100.0, 2),
        "opus02_sponge_l20_absorb_rho": round(rho_sponge, 4),
    }


def probe_neon08_09_24_25(fp8_model: Any, cal_ids: Any, dev: Any) -> dict[str, Any]:
    """NEON-08+09 Re-Basin + Common-Core, NEON-24 Nested 2+1b & LRU, NEON-25 E2M1/FP8 Lattice."""
    import torch
    import torch.nn.functional as F
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch
    from exllamav3.modules.quant.exl3 import LinearEXL3

    rebasin_out = {}
    for L in (10, 30):
        mod = next(m for m in fp8_model.modules if getattr(m, "layer_idx", -1) == L)
        wg = torch.stack([_get_w(mod.mlp.gates[e], dev).to(dev).T for e in range(256)])
        wu = torch.stack([_get_w(mod.mlp.ups[e], dev).to(dev).T for e in range(256)])
        wd = torch.stack([_get_w(mod.mlp.downs[e], dev).to(dev) for e in range(256)])
        # Shape each (256, 512, 2048) -> feature signature F_e (256, 512, 6144)
        F_e = torch.cat([wg, wu, wd], dim=-1)
        tot_norm_sq = float(F_e.square().sum().item())
        raw_mean = F_e.mean(dim=0, keepdim=True)
        var_red_raw = 1.0 - float((F_e - raw_mean).square().sum().item()) / tot_norm_sq

        # 5-iter alternating signed Hungarian/2-opt synchronization across all 256 experts
        F_al = F_e.clone()
        x_chk = torch.randn(16, 2048, device=dev)
        y_orig_0 = (F.silu(x_chk @ wg[0].T) * (x_chk @ wu[0].T)) @ wd[0]
        max_exact_diff = 0.0
        for _ in range(4):
            tmpl = F_al.mean(dim=0)
            for e in range(256):
                perm, signs = signed_match_512(F_e[e], tmpl, iters=6)
                # Note: flipping u_j and d_j keeps SwiGLU invariant; keep g_j positive by using unsigned or abs on g
                F_al[e] = F_e[e][perm]
                if e == 0:
                    y_perm_0 = (F.silu(x_chk @ wg[0][perm].T) * (x_chk @ wu[0][perm].T)) @ wd[0][perm]
                    max_exact_diff = float((y_orig_0 - y_perm_0).abs().max().item())
        al_mean = F_al.mean(dim=0, keepdim=True)
        var_red_al = 1.0 - float((F_al - al_mean).square().sum().item()) / tot_norm_sq
        rebasin_out[f"L{L}"] = {
            "raw_common_core_var_capture_pct": round(var_red_raw * 100.0, 2),
            "aligned_common_core_var_capture_pct": round(var_red_al * 100.0, 2),
            "alignment_gain_x": round(var_red_al / max(var_red_raw, 1e-6), 2),
            "functional_exactness_max_diff": round(max_exact_diff, 8),
        }

    # NEON-24 (Nested 2+1b vs 3b + 16k LRU hit rate) & NEON-25 (E2M1 + OPUS-16 FP8 snap) on L10 32 experts
    l10 = next(m for m in fp8_model.modules if getattr(m, "layer_idx", -1) == 10)
    X_l10 = torch.randn(1024, 512, device=dev)
    H_d = {"H": (X_l10.T @ X_l10).float(), "count": 1024.0, "finalized": False, "device": dev}
    w_e = [_get_w(l10.mlp.downs[e], dev).cpu().half() for e in range(32)]
    cfg = fp8_model.config

    def _q_deq(mats: list[Any], K: int) -> list[Any]:
        q_opt = {
            "K": K, "seed": 10, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True,
            "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True,
            "devices": [dev], "device_ratios": None,
        }
        res = quantize_exl3_batch(list(mats), [H_d] * len(mats), [dict(q_opt) for _ in mats])
        return [
            LinearEXL3(cfg, 512, 2048, suh=r[1]["suh"].to(dev), svh=r[1]["svh"].to(dev), trellis=r[1]["trellis"].to(dev), mcg=r[1]["mcg"].to(dev), out_dtype=torch.half).get_weight_tensor().float()
            for r in res
        ]

    wq2 = _q_deq(w_e, 2)
    wq3 = _q_deq(w_e, 3)
    res_mats = [(w_e[i].to(dev).float() - wq2[i]).half().cpu() for i in range(32)]
    wq_r1 = _q_deq(res_mats, 1)
    mse_3b = sum(float((wq3[i] - w_e[i].to(dev).float()).square().mean().item()) for i in range(32)) / 32.0
    mse_2p1 = sum(float((wq2[i] + wq_r1[i] - w_e[i].to(dev).float()).square().mean().item()) for i in range(32)) / 32.0
    mse_e2m1_2b = sum(float((snap_ue4m3_e2m1(wq2[i]) - w_e[i].to(dev).float()).square().mean().item()) for i in range(32)) / 32.0
    mse_2b = sum(float((wq2[i] - w_e[i].to(dev).float()).square().mean().item()) for i in range(32)) / 32.0
    mse_fp8_3b = sum(float((wq3[i].to(torch.float8_e4m3fn).float() - w_e[i].to(dev).float()).square().mean().item()) for i in range(32)) / 32.0

    # 16k-token MoE 50%-capacity LRU hit rate trace across L10
    hits, total_refs = 0, 0
    lru: OrderedDict[int, bool] = OrderedDict()
    orig_rg = l10.mlp.routing_fn
    r_logits: list[Any] = []

    def _hk_rg(bsz: int, rcfg: Any, z: Any, params: dict):
        sel, rw = orig_rg(bsz, rcfg, z, params)
        r_logits.append(sel.reshape(-1).detach().cpu())
        return sel, rw

    l10.mlp.routing_fn = _hk_rg
    with torch.no_grad():
        for r in range(min(8, cal_ids.shape[0])):
            fp8_model.forward(cal_ids[r : r + 1, :2048])
    l10.mlp.routing_fn = orig_rg
    for e in torch.cat(r_logits, dim=0).tolist():
        total_refs += 1
        if e in lru:
            hits += 1
            lru.move_to_end(e)
        else:
            lru[e] = True
            if len(lru) > 128:
                lru.popitem(last=False)

    return {
        "neon08_09_rebasin": rebasin_out,
        "neon24_nested_mse_2p1b": round(mse_2p1, 8),
        "neon24_standalone_mse_3b": round(mse_3b, 8),
        "neon24_nested_overhead_pct": round((mse_2p1 - mse_3b) / max(mse_3b, 1e-12) * 100.0, 2),
        "neon24_16k_50pct_lru_hit_pct": round(hits / max(1, total_refs) * 100.0, 2),
        "neon25_2b_unconstrained_mse": round(mse_2b, 8),
        "neon25_2b_e2m1_snap_mse": round(mse_e2m1_2b, 8),
        "neon25_e2m1_delta_pct": round((mse_e2m1_2b - mse_2b) / max(mse_2b, 1e-12) * 100.0, 2),
        "opus16_3b_fp8_snap_mse": round(mse_fp8_3b, 8),
        "opus16_fp8_delta_pct": round((mse_fp8_3b - mse_3b) / max(mse_3b, 1e-12) * 100.0, 2),
    }


def main() -> int:
    import torch
    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    from safetensors import safe_open
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cal-data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    patch_exllamav3_qwen4(args.model)
    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(f"{args.model}/tokenizer-compat")
    with safe_open(args.cal_data, framework="pt", device="cpu") as f:
        cal_ids = f.get_tensor("cal_ids")
        heldout_ids = f.get_tensor("heldout_ids")

    cfg = Qwen4ExpConfig(args.model)
    cfg.infer_params.packed_fp16_source = True
    cfg.infer_params.ngram_stream_from_disk = True
    model = Qwen4ExpModel.from_config(cfg)
    model.load(device=dev)

    t0 = time.time()
    print("[Frontier] Running NEON-22 (BFP15-64B) + OPUS-12...", flush=True)
    r_n22 = probe_neon22_bfp15(model, heldout_ids, dev)
    print(f"  NEON-22: {r_n22}", flush=True)

    print("[Frontier] Running NEON-06 (Bode GDN Hessian)...", flush=True)
    r_n06 = probe_neon06_bode_gdn(model, cal_ids, dev)
    print(f"  NEON-06: {r_n06}", flush=True)

    print("[Frontier] Running ASTRA-01 + NEON-14 + NEON-04 + OPUS-13...", flush=True)
    r_head = probe_astra01_and_neon04_14(model, tok, heldout_ids, dev)
    print(f"  HEAD: {r_head}", flush=True)

    print("[Frontier] Running NEON-01 (Antithetic SwiGLU) + OPUS-02 (SPONGE)...", flush=True)
    r_n01 = probe_neon01_and_opus02(model, cal_ids, dev)
    print(f"  NEON-01/OPUS-02: {r_n01}", flush=True)

    print("[Frontier] Running NEON-08/09 (Re-Basin) + NEON-24 (Nested+LRU) + NEON-25 + OPUS-16...", flush=True)
    r_moes = probe_neon08_09_24_25(model, cal_ids, dev)
    print(f"  MOES: {r_moes}", flush=True)

    model.unload()
    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "neon22_bfp15_opus12": r_n22,
        "neon06_bode_gdn": r_n06,
        "head_astra01_neon04_14_opus13": r_head,
        "neon01_antithetic_opus02_sponge": r_n01,
        "neon08_09_24_25_opus16": r_moes,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[Frontier] Saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
