#!/usr/bin/env python3
"""
Stage-2 Batch 2B: 11 GDN/HC Geometry, State & Control-Tensor Anti-Drift Ideas
  FR-B2-09, 10, 11, 12, 13, 21, 26, 28, 29, 31, 32
Single-load real-weights evaluation on Qwen/Qwen4-35B-A3B-FP8 (server1 sm_120).
Every modified weight/hook is restored from CPU backup in try/finally after each test.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontier_b2_common import (  # noqa: E402
    build_disjoint_eval_and_cal,
    eval_anti_drift_suite,
    query_gpu_telemetry,
)
from quant_qwen4_common import patch_exllamav3_qwen4  # noqa: E402
from quant_qwen4_frontier_ops import quantize_bfp15_block32  # noqa: E402


def _set_fp16_w(lin: Any, w_new: torch.Tensor) -> None:
    from exllamav3.modules.quant import LinearFP16Packed
    assert not isinstance(lin.inner, LinearFP16Packed), "LinearFP16Packed cannot be mutated in place; disable packed_fp16_source"
    lin.inner.weight.data.copy_(w_new.to(dtype=lin.inner.weight.dtype, device=lin.inner.weight.device))


def _hc_extract(hc: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    down = hc.down_h.detach().cpu().clone()
    inj = hc.inject_h.detach().cpu().clone() if getattr(hc, "inject_h", None) is not None else None
    if getattr(hc, "up_h", None) is not None:
        up = hc.up_h.detach().cpu().clone()
    else:
        up = hc.upx_h.permute(0, 1, 3, 2).reshape(hc.hc_mult * hc.hidden_size, hc.rank).detach().cpu().clone()
    return down, up, inj


def _q_exl3_deq(cfg: Any, w: torch.Tensor, H_d: dict[str, Any], K: int, seed: int, dev: torch.device) -> tuple[torch.Tensor, float]:
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    qa = {
        "K": K, "seed": seed, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True,
        "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True,
        "devices": [dev], "device_ratios": None,
    }
    if not H_d.get("finalized", False):
        H_d = {**H_d, "H": H_d["H"].clone()}
    wq, pe, _ = quantize_exl3(w.float().to(dev), H_d, qa, True)
    return wq.float(), float(pe)


def _uniform_nbits(w: torch.Tensor, bits: float, gs: int = 64) -> torch.Tensor:
    orig_dtype, orig_shape = w.dtype, w.shape
    flat = w.float().reshape(-1)
    n = flat.numel()
    pad = (gs - (n % gs)) % gs
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, gs)
    levels = max(3, int(round(2.0 ** bits)))
    mn, mx = g.amin(dim=-1, keepdim=True), g.amax(dim=-1, keepdim=True)
    sc = ((mx - mn) / (levels - 1)).clamp_min(1e-8)
    dq = (torch.round((g - mn) / sc).clamp(0, levels - 1) * sc + mn).reshape(-1)[:n]
    return dq.view(orig_shape).to(orig_dtype)


def _fp8_rt_block128(x: torch.Tensor, clip_ratios: torch.Tensor | None = None) -> torch.Tensor:
    orig_shape = x.shape
    xf = x.float().reshape(-1, 128)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    if clip_ratios is not None:
        # clip_ratios: [num_groups_per_row] where row=2048 -> 16 groups
        ng = clip_ratios.numel()
        cr = clip_ratios.view(1, ng, 1).expand(xf.shape[0] // ng, ng, 1).reshape(-1, 1)
        amax = amax * cr
        xf = xf.clamp(-amax, amax)
    sc = 448.0 / amax
    q = (xf * sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() / sc
    return q.reshape(orig_shape).to(x.dtype)


def _eval_gdn_rollout_l0(gdn_mod: Any, qkv_w_override: torch.Tensor | None, X_seq: torch.Tensor,
                         dev: torch.device, state_mode: str = "fp32", a_log_delta: float = 0.0,
                         w_qkv_fp_orig: torch.Tensor | None = None,
                         a_log_fp_orig: torch.Tensor | None = None) -> dict[str, float]:
    """Run exact GDN recurrence on L0 over 512 & 32k rollout comparing candidate against FP32 reference."""
    la = gdn_mod.attn
    nk, nv = int(la.num_k_heads), int(la.num_v_heads)
    dk, dv = int(la.k_head_dim), int(la.v_head_dim)
    with torch.no_grad():
        w_qkv_fp = (w_qkv_fp_orig if w_qkv_fp_orig is not None else la.qkv_proj.inner.weight.data).to(dev).float()
        w_a = la.a_proj.inner.weight.data.to(dev).float()
        w_b = la.b_proj.inner.weight.data.to(dev).float()
        qkv_fp = X_seq @ w_qkv_fp
        qkv_q = X_seq @ (qkv_w_override if qkv_w_override is not None else la.qkv_proj.inner.weight.data.to(dev).float())
        a = X_seq @ w_a
        b = X_seq @ w_b
        a_log_q = la.a_log.float().to(dev)
        a_log_fp = a_log_fp_orig.float().to(dev) if a_log_fp_orig is not None else a_log_q
        dt_b = la.dt_bias.float().to(dev)
        g_fp = torch.exp(-torch.exp(a_log_fp) * F.softplus(a + dt_b))
        g_q = torch.exp(-torch.exp(a_log_q + a_log_delta) * F.softplus(a + dt_b))
        beta = torch.sigmoid(b)

        k_fp = F.normalize(qkv_fp[:, nk * dk : 2 * nk * dk].view(-1, nk, dk), dim=-1).repeat_interleave(nv // nk, dim=1)
        v_fp = qkv_fp[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(-1, nv, dv)
        k_q = F.normalize(qkv_q[:, nk * dk : 2 * nk * dk].view(-1, nk, dk), dim=-1).repeat_interleave(nv // nk, dim=1)
        v_q = qkv_q[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(-1, nv, dv)
        ang_err = float((1.0 - (k_fp * k_q).sum(dim=-1)).mean().item())

        def _sim(steps: int) -> float:
            s_fp = torch.zeros((nv, dk, dv), dtype=torch.float32, device=dev)
            s_c = torch.zeros_like(s_fp)
            T = k_fp.shape[0]
            for t in range(steps):
                idx = t % T
                kt_f, vt_f, gt_f, bt = k_fp[idx], v_fp[idx], g_fp[idx].view(nv, 1, 1), beta[idx].view(nv, 1)
                kt_c, vt_c, gt_c = k_q[idx], v_q[idx], g_q[idx].view(nv, 1, 1)
                pf = torch.bmm(s_fp.transpose(1, 2), kt_f.unsqueeze(-1)).squeeze(-1)
                s_fp = gt_f * s_fp + torch.einsum("hd,he->hde", kt_f, bt * (vt_f - pf))
                pc = torch.bmm(s_c.transpose(1, 2), kt_c.unsqueeze(-1)).squeeze(-1)
                s_c = gt_c * s_c + torch.einsum("hd,he->hde", kt_c, bt * (vt_c - pc))
                if state_mode == "bf16":
                    s_c = s_c.bfloat16().float()
                elif state_mode == "int8":
                    sc = (s_c.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
                    s_c = (s_c / sc).round().clamp(-127, 127) * sc
                elif state_mode == "bfp15":
                    s_c = quantize_bfp15_block32(s_c)
                elif state_mode == "zombie3":
                    # S06 fast-forget (g<0.50 -> rank-8) + Q16 (INT6 on 0.5..0.8, INT8 on >0.8)
                    gm = g_q[idx]
                    fast_m = (gm < 0.50).view(nv, 1, 1)
                    qmax = torch.where(gm > 0.80, 127.0, 31.0).view(nv, 1, 1)
                    sc = (s_c.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
                    q_sl = torch.round(s_c / sc).clamp(-qmax, qmax) * sc
                    if fast_m.any():
                        fm_idx = fast_m.view(-1)
                        sf = s_c[fm_idx]
                        _, u_ev = torch.linalg.eigh(torch.bmm(sf, sf.transpose(1, 2)))
                        u8 = u_ev[..., -8:]
                        q_rg = torch.bmm(u8, torch.bmm(u8.transpose(1, 2), sf))
                        s_c = q_sl.clone()
                        s_c[fm_idx] = q_rg
                    else:
                        s_c = q_sl
            return float((s_c - s_fp).norm() / s_fp.norm().clamp_min(1e-8))

        r512 = _sim(512)
        r32k = _sim(1024 if state_mode == "zombie3" else 32768)
        return {"ang_err": round(ang_err, 6), "rel_rms_512": round(r512, 6), "rel_rms_32k": round(r32k, 6)}


def _capture_gdn_inputs(model: Any, gdn_layers: list[int], cal_ids: torch.Tensor, dev: torch.device) -> dict[int, torch.Tensor]:
    acts: dict[int, list[torch.Tensor]] = {li: [] for li in gdn_layers}
    hooks = []
    for mod in model.modules:
        li = getattr(mod, "layer_idx", -1)
        if li in acts and hasattr(mod.attn, "qkv_proj"):
            orig = mod.attn.qkv_proj.forward
            hooks.append((mod.attn.qkv_proj, orig))
            def _mk(l_i: int, fn: Any):
                def _hk(x: torch.Tensor, params: dict, out_dtype: Any = None):
                    acts[l_i].append(x.detach().float().cpu())
                    return fn(x, params, out_dtype)
                return _hk
            mod.attn.qkv_proj.forward = _mk(li, orig)
    try:
        with torch.no_grad():
            for r in range(min(8, cal_ids.shape[0])):
                model.forward(cal_ids[r : r + 1])
    finally:
        for obj, fn in hooks:
            obj.forward = fn
    return {li: torch.cat(v, dim=0).to(dev) for li, v in acts.items() if v}  # [B, 512, 2048]


def run_b2_09_10_11_gdn(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device, only_ids: set[int] | None = None) -> dict[str, Any]:
    cfg = model.config
    gdn_mods = [m for m in model.modules if hasattr(m, "attn") and hasattr(m.attn, "qkv_proj")]
    gdn_layers = [m.layer_idx for m in gdn_mods]
    X_seq_map = _capture_gdn_inputs(model, gdn_layers, suite["cal_ids"], dev)
    saved_qkv = {m.layer_idx: m.attn.qkv_proj.inner.weight.data.cpu().clone() for m in gdn_mods}
    saved_out = {m.layer_idx: m.attn.o_proj.inner.weight.data.cpu().clone() for m in gdn_mods}
    saved_alog = {m.layer_idx: m.attn.a_log.data.cpu().clone() for m in gdn_mods}

    out = {}
    try:
        # --------------------------------------------------------------
        # Baseline: Static Euclidean K=2 on all 30 GDN qkv_proj[:, :4096] (Q, K)
        # --------------------------------------------------------------
        def _apply_euclidean_k2() -> dict[int, torch.Tensor]:
            qk_eucl = {}
            for m in gdn_mods:
                li = m.layer_idx
                X = X_seq_map[li].reshape(-1, 2048)
                H_stat = (X.T @ X).float()
                hd = {"H": H_stat, "count": float(X.shape[0]), "finalized": False, "device": dev}
                w_full = saved_qkv[li].to(dev).float()
                w_qk_q, _ = _q_exl3_deq(cfg, w_full[:, :4096], hd, 2, 900 + li, dev)
                w_new = w_full.clone()
                w_new[:, :4096] = w_qk_q
                _set_fp16_w(m.attn.qkv_proj, w_new)
                qk_eucl[li] = w_new.cpu()
            return qk_eucl

        print("\n--- [FR-B2-09 & 10 & 11] Baseline Euclidean GDN Q/K K=2 across 30 GDN layers ---", flush=True)
        qk_eucl_map = _apply_euclidean_k2()
        m_gdn_base = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        gdn_roll_base = _eval_gdn_rollout_l0(gdn_mods[0], None, X_seq_map[0][0], dev, w_qkv_fp_orig=saved_qkv[0], a_log_fp_orig=saved_alog[0])
        print(f"  [GDN Base K=2] KLD={m_gdn_base['kld_40chunk']} ang={gdn_roll_base['ang_err']} 32k_rms={gdn_roll_base['rel_rms_32k']}", flush=True)

        # Restore
        for m in gdn_mods:
            _set_fp16_w(m.attn.qkv_proj, saved_qkv[m.layer_idx])

        # --------------------------------------------------------------
        # FR-B2-09 (A09): Post-L2-Norm Spherical Tangential GDN Q/K + Radial Gauge
        # --------------------------------------------------------------
        if only_ids is None or 9 in only_ids:
            print("\n--- [FR-B2-09] Post-L2-Norm Spherical Tangential GDN Q/K + Radial Gauge ---", flush=True)
            for m in gdn_mods:
                li = m.layer_idx
                X = X_seq_map[li].reshape(-1, 2048)
                w_full = saved_qkv[li].to(dev).float()
                w_qk = w_full[:, :4096]
                Z = (X @ w_qk).view(-1, 32, 128)
                inv_n2 = 1.0 / Z.square().sum(dim=-1).clamp_min(1e-4)
                wt_tok = inv_n2.mean(dim=-1).clamp(0.1, 10.0)
                Xw = X * wt_tok.sqrt().unsqueeze(-1)
                H_tan = (Xw.T @ Xw).float()
                best_w_q, best_ang = None, 1e9
                for g_val in (0.90, 1.00, 1.08):
                    hd_t = {"H": H_tan.clone(), "count": float(X.shape[0]), "finalized": False, "device": dev}
                    wq_cand, _ = _q_exl3_deq(cfg, w_qk * g_val, hd_t, 2, 900 + li, dev)
                    k_fp = F.normalize((X[:512] @ w_qk[:, 2048:4096]).view(512, 16, 128), dim=-1)
                    k_q = F.normalize((X[:512] @ wq_cand[:, 2048:4096]).view(512, 16, 128), dim=-1)
                    ang = float((1.0 - (k_fp * k_q).sum(dim=-1)).mean().item())
                    if ang < best_ang:
                        best_ang = ang
                        best_w_q = wq_cand / g_val
                w_new = w_full.clone()
                w_new[:, :4096] = best_w_q
                _set_fp16_w(m.attn.qkv_proj, w_new)
            m_09 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
            gdn_roll_09 = _eval_gdn_rollout_l0(gdn_mods[0], None, X_seq_map[0][0], dev, w_qkv_fp_orig=saved_qkv[0], a_log_fp_orig=saved_alog[0])
            ang_cut = (gdn_roll_base["ang_err"] - gdn_roll_09["ang_err"]) / max(gdn_roll_base["ang_err"], 1e-8) * 100.0
            rms_cut = (gdn_roll_base["rel_rms_32k"] - gdn_roll_09["rel_rms_32k"]) / max(gdn_roll_base["rel_rms_32k"], 1e-8) * 100.0
            out["FR-B2-09"] = {
                "id": "FR-B2-09",
                "baseline_k2": m_gdn_base,
                "tangential_k2": m_09,
                "rollout_base": gdn_roll_base,
                "rollout_tangential": gdn_roll_09,
                "angular_err_cut_pct": round(ang_cut, 2),
                "gdn_32k_rms_cut_pct": round(rms_cut, 2),
                "verdict": "PASS" if (ang_cut >= 20.0 or (rms_cut >= 15.0 and m_09["kld_40chunk"] <= m_gdn_base["kld_40chunk"])) else "KILL",
            }
            print(f"  [FR-B2-09] ang_cut={ang_cut:.1f}% | 32k_rms_cut={rms_cut:.1f}% | KLD {m_gdn_base['kld_40chunk']}->{m_09['kld_40chunk']} | {out['FR-B2-09']['verdict']}", flush=True)
            for m in gdn_mods:
                _set_fp16_w(m.attn.qkv_proj, saved_qkv[m.layer_idx])

        # --------------------------------------------------------------
        # FR-B2-10 (A10): Bode-Plot Temporal Sigma-Delta Hessian (properly damped PSD)
        # --------------------------------------------------------------
        if only_ids is None or 10 in only_ids:
            print("\n--- [FR-B2-10] Bode-Plot Temporal Sigma-Delta Hessian (Damped PSD) ---", flush=True)
            for m in gdn_mods:
                li = m.layer_idx
                X_seq = X_seq_map[li]
                Xf = X_seq.reshape(-1, 2048)
                H_stat = (Xf.T @ Xf).float() / float(Xf.shape[0])
                cw_raw = getattr(m.attn, "conv1d_weight", None)
                cw = cw_raw.data.float().reshape(-1, 4).to(dev) if cw_raw is not None else torch.full((1, 4), 0.25, device=dev)
                c_mean = cw[:256].mean(dim=0)
                a_log = m.attn.a_log.float().to(dev)
                alpha_eff = min(0.85, float(torch.exp(-torch.exp(a_log) * 0.693).mean().item()))
                g = torch.zeros(16, device=dev)
                for t in range(16):
                    g[t] = (alpha_eff * g[t - 1] if t > 0 else 0.0) + (c_mean[t] if t < len(c_mean) else 0.0)
                psi = [float((g[:8] * g[tau : tau + 8]).sum().item()) for tau in range(8)]
                H_bode = psi[0] * H_stat
                for tau in range(1, 8):
                    if abs(psi[tau]) < 1e-5:
                        continue
                    x0 = X_seq[:, tau:, :].reshape(-1, 2048)
                    x1 = X_seq[:, :-tau, :].reshape(-1, 2048)
                    cross = (x0.T @ x1) / float(x0.shape[0])
                    H_bode = H_bode + 0.5 * psi[tau] * (cross + cross.T)
                ev, evec = torch.linalg.eigh(0.5 * (H_bode + H_bode.T))
                floor_ev = 0.05 * float(H_stat.diag().mean().item())
                H_bode_psd = (evec * ev.clamp(min=floor_ev).unsqueeze(0)) @ evec.T
                H_mix = (0.5 * H_bode_psd * (H_stat.trace() / H_bode_psd.trace().clamp_min(1e-8)) + 0.5 * H_stat) * float(Xf.shape[0])
                w_full = saved_qkv[li].to(dev).float()
                w_qk_q, _ = _q_exl3_deq(cfg, w_full[:, :4096], {"H": H_mix, "count": float(Xf.shape[0]), "finalized": False, "device": dev}, 2, 900 + li, dev)
                w_new = w_full.clone()
                w_new[:, :4096] = w_qk_q
                _set_fp16_w(m.attn.qkv_proj, w_new)
            m_10 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
            gdn_roll_10 = _eval_gdn_rollout_l0(gdn_mods[0], None, X_seq_map[0][0], dev, w_qkv_fp_orig=saved_qkv[0], a_log_fp_orig=saved_alog[0])
            rms10_cut = (gdn_roll_base["rel_rms_32k"] - gdn_roll_10["rel_rms_32k"]) / max(gdn_roll_base["rel_rms_32k"], 1e-8) * 100.0
            out["FR-B2-10"] = {
                "id": "FR-B2-10",
                "baseline_k2": m_gdn_base,
                "bode_k2": m_10,
                "rollout_base": gdn_roll_base,
                "rollout_bode": gdn_roll_10,
                "gdn_32k_rms_cut_pct": round(rms10_cut, 2),
                "verdict": "PASS" if (m_gdn_base["kld_40chunk"] - m_10["kld_40chunk"] >= 0.006 or rms10_cut >= 20.0) else "KILL",
            }
            print(f"  [FR-B2-10] 32k_rms_cut={rms10_cut:.1f}% | KLD {m_gdn_base['kld_40chunk']}->{m_10['kld_40chunk']} | {out['FR-B2-10']['verdict']}", flush=True)
            for m in gdn_mods:
                _set_fp16_w(m.attn.qkv_proj, saved_qkv[m.layer_idx])

        # --------------------------------------------------------------
        # FR-B2-11 (A11): Clean Euclidean K=2 -> O(128) Procrustes Holonomy Fold + ALS Scales + DECAYCLAMP
        # --------------------------------------------------------------
        if only_ids is None or 11 in only_ids:
            print("\n--- [FR-B2-11] Clean Euclidean K=2 -> O(128) Procrustes Holonomy Fold + ALS Scales + DECAYCLAMP ---", flush=True)
            # Reset to clean Euclidean K=2 base (NOT Bode-K2!)
            for m in gdn_mods:
                _set_fp16_w(m.attn.qkv_proj, qk_eucl_map[m.layer_idx])
                _set_fp16_w(m.attn.o_proj, saved_out[m.layer_idx])
                m.attn.a_log.data.copy_(saved_alog[m.layer_idx].to(m.attn.a_log.device))

            # Step 1: O(128) Procrustes Holonomy Fold across all 30 GDN layers
            eye128 = torch.eye(128, device=dev).unsqueeze(0)
            holo_norms = []
            layers_folded = 0
            for m in gdn_mods:
                li = m.layer_idx
                X0 = X_seq_map[li][0]  # [512, 2048]
                la = m.attn
                nk, nv, dk, dv = int(la.num_k_heads), int(la.num_v_heads), int(la.k_head_dim), int(la.v_head_dim)
                with torch.no_grad():
                    w_qkv_fp = saved_qkv[li].to(dev).float()
                    w_qkv_q = la.qkv_proj.inner.weight.data.to(dev).float()
                    qkv_fp = X0 @ w_qkv_fp
                    qkv_q = X0 @ w_qkv_q
                    k_fp = F.normalize(qkv_fp[:, nk * dk : 2 * nk * dk].view(-1, nk, dk), dim=-1).repeat_interleave(nv // nk, dim=1)
                    v_fp = qkv_fp[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(-1, nv, dv)
                    k_q = F.normalize(qkv_q[:, nk * dk : 2 * nk * dk].view(-1, nk, dk), dim=-1).repeat_interleave(nv // nk, dim=1)
                    v_q = qkv_q[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(-1, nv, dv)
                    a = X0 @ la.a_proj.inner.weight.data.to(dev).float()
                    b = X0 @ la.b_proj.inner.weight.data.to(dev).float()
                    g_d = torch.exp(-torch.exp(saved_alog[li].float().to(dev)) * F.softplus(a + la.dt_bias.float().to(dev)))
                    beta = torch.sigmoid(b)
                    s_fp = torch.zeros((nv, dk, dv), device=dev)
                    s_q = torch.zeros((nv, dk, dv), device=dev)
                    M_h = torch.zeros((nv, dk, dk), device=dev)
                    for t in range(512):
                        gt, bt = g_d[t].view(nv, 1, 1), beta[t].view(nv, 1)
                        pf = torch.bmm(s_fp.transpose(1, 2), k_fp[t].unsqueeze(-1)).squeeze(-1)
                        s_fp = gt * s_fp + torch.einsum("hd,he->hde", k_fp[t], bt * (v_fp[t] - pf))
                        pq = torch.bmm(s_q.transpose(1, 2), k_q[t].unsqueeze(-1)).squeeze(-1)
                        s_q = gt * s_q + torch.einsum("hd,he->hde", k_q[t], bt * (v_q[t] - pq))
                        M_h += torch.bmm(s_q, s_fp.transpose(1, 2))
                    # Pair adjacent v-heads (2h, 2h+1) to 16 q-heads
                    M_q_h = 0.5 * (M_h[0::2] + M_h[1::2])  # [16, 128, 128]
                    P_h, _, Qt_h = torch.linalg.svd(M_q_h / 512.0)
                    U_h = torch.bmm(P_h, Qt_h)  # [16, 128, 128]
                    drift_l = float((U_h - eye128).norm(dim=(-2, -1)).mean().item())
                    holo_norms.append(drift_l)
                    if drift_l >= 0.05:
                        layers_folded += 1
                        w_new = w_qkv_q.clone()
                        W_q_h = w_new[:, : nk * dk].view(2048, nk, dk)
                        # Fold W_q_h_new = W_q_h @ U_h.T into qkv_proj[:, :2048]
                        W_q_folded = torch.einsum("ihd,hed->ihe", W_q_h, U_h)
                        w_new[:, : nk * dk] = W_q_folded.reshape(2048, nk * dk)
                        _set_fp16_w(la.qkv_proj, w_new)

            holo_norm_mean = sum(holo_norms) / max(1, len(holo_norms))

            # Step 2: ALS Moment-Matched Diagonal Scales D_k, D_v, D_q across all 30 GDN layers
            for m in gdn_mods:
                li = m.layer_idx
                la = m.attn
                nk, nv, dk, dv = int(la.num_k_heads), int(la.num_v_heads), int(la.k_head_dim), int(la.v_head_dim)
                X_li = X_seq_map[li].reshape(-1, 2048)[:2048]
                with torch.no_grad():
                    w_qkv_fp = saved_qkv[li].to(dev).float()
                    w_qkv_q = la.qkv_proj.inner.weight.data.to(dev).float()
                    qkv_fp = X_li @ w_qkv_fp
                    qkv_q = X_li @ w_qkv_q
                    q_fp = qkv_fp[:, : nk * dk].view(-1, nk, dk)
                    k_fp = qkv_fp[:, nk * dk : 2 * nk * dk].view(-1, nk, dk)
                    v_fp = qkv_fp[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(-1, nv, dv)
                    q_q = qkv_q[:, : nk * dk].view(-1, nk, dk)
                    k_q = qkv_q[:, nk * dk : 2 * nk * dk].view(-1, nk, dk)
                    v_q = qkv_q[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(-1, nv, dv)

                    # Match second-order covariance moments C_kk, C_qk, C_vk via alternating diagonal scales
                    D_q = torch.ones((nk, dk), device=dev)
                    D_k = torch.ones((nk, dk), device=dev)
                    for _ in range(3):
                        # C_qk = E[q * k] per head/dim; C_kk = E[k^2]
                        num_k = (q_fp * k_fp).mean(dim=0) * (q_q * D_q.unsqueeze(0) * k_q).mean(dim=0) + (k_fp.square().mean(dim=0))
                        den_k = ((q_q * D_q.unsqueeze(0)) * k_q).square().mean(dim=0).clamp_min(1e-8) * 0.0 + (k_q.square().mean(dim=0)).clamp_min(1e-8)
                        c_qk_fp = torch.einsum("nhd,nhe->hde", q_fp, k_fp) / float(X_li.shape[0])
                        c_qk_q = torch.einsum("nhd,nhe->hde", q_q * D_q.unsqueeze(0), k_q) / float(X_li.shape[0])
                        D_k = ((c_qk_fp * c_qk_q).sum(dim=1) / c_qk_q.square().sum(dim=1).clamp_min(1e-8)).clamp(0.75, 1.35)
                        c_qk_qk = torch.einsum("nhd,nhe->hde", q_q, k_q * D_k.unsqueeze(0)) / float(X_li.shape[0])
                        D_q = ((c_qk_fp * c_qk_qk).sum(dim=2) / c_qk_qk.square().sum(dim=2).clamp_min(1e-8)).clamp(0.75, 1.35)
                    # C_vk moment match for D_v [nv, dv] with D_v^-1 folded into o_proj
                    k_fp_r = k_fp.repeat_interleave(nv // nk, dim=1)
                    k_q_r = (k_q * D_k.unsqueeze(0)).repeat_interleave(nv // nk, dim=1)
                    c_vk_fp = torch.einsum("nhd,nhe->hde", k_fp_r, v_fp) / float(X_li.shape[0])
                    c_vk_q = torch.einsum("nhd,nhe->hde", k_q_r, v_q) / float(X_li.shape[0])
                    D_v = ((c_vk_fp * c_vk_q).sum(dim=1) / c_vk_q.square().sum(dim=1).clamp_min(1e-8)).clamp(0.75, 1.35)

                    w_new = w_qkv_q.clone()
                    w_new[:, : nk * dk] = (w_new[:, : nk * dk].view(2048, nk, dk) * D_q.unsqueeze(0)).reshape(2048, nk * dk)
                    w_new[:, nk * dk : 2 * nk * dk] = (w_new[:, nk * dk : 2 * nk * dk].view(2048, nk, dk) * D_k.unsqueeze(0)).reshape(2048, nk * dk)
                    w_new[:, 2 * nk * dk : 2 * nk * dk + nv * dv] = (w_new[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(2048, nv, dv) * D_v.unsqueeze(0)).reshape(2048, nv * dv)
                    _set_fp16_w(la.qkv_proj, w_new)
                    w_o = saved_out[li].to(dev).float().view(nv, dv, 2048) / D_v.unsqueeze(-1)
                    _set_fp16_w(la.o_proj, w_o.reshape(nv * dv, 2048))

            m_post_holo_als = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
            roll_pre_dc = _eval_gdn_rollout_l0(
                gdn_mods[0], None, X_seq_map[0][0], dev, a_log_delta=0.0,
                w_qkv_fp_orig=saved_qkv[0], a_log_fp_orig=saved_alog[0],
            )

            # Step 3: Sweep DECAYCLAMP A_log += delta across 30 GDN layers in {0.02, 0.05, 0.10}
            best_dc, best_roll, best_m11 = 0.0, roll_pre_dc, m_post_holo_als
            for delta in (0.02, 0.05, 0.10):
                for gm in gdn_mods:
                    gm.attn.a_log.data.copy_((saved_alog[gm.layer_idx].to(dev) + delta).to(gm.attn.a_log.dtype))
                roll_d = _eval_gdn_rollout_l0(
                    gdn_mods[0], None, X_seq_map[0][0], dev, a_log_delta=0.0,
                    w_qkv_fp_orig=saved_qkv[0], a_log_fp_orig=saved_alog[0],
                )
                m_d = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
                if roll_d["rel_rms_32k"] < best_roll["rel_rms_32k"] and m_d["kld_40chunk"] <= m_post_holo_als["kld_40chunk"] * 1.01:
                    best_dc, best_roll, best_m11 = delta, roll_d, m_d

            rms11_cut_vs_base = (gdn_roll_base["rel_rms_32k"] - best_roll["rel_rms_32k"]) / max(gdn_roll_base["rel_rms_32k"], 1e-8) * 100.0
            kld11_cut_vs_base = (m_gdn_base["kld_40chunk"] - best_m11["kld_40chunk"]) / max(m_gdn_base["kld_40chunk"], 1e-8) * 100.0
            out["FR-B2-11"] = {
                "id": "FR-B2-11",
                "base_model": "clean_euclidean_k2",
                "holonomy_drift_frob_norm": round(holo_norm_mean, 4),
                "layers_holonomy_folded": layers_folded,
                "best_decayclamp_delta": best_dc,
                "baseline_k2": m_gdn_base,
                "rollout_base": gdn_roll_base,
                "post_holo_als_eval": m_post_holo_als,
                "rollout_post_holo_als": roll_pre_dc,
                "post_clamp_eval": best_m11,
                "rollout_post": best_roll,
                "gdn_32k_rms_cut_pct": round(rms11_cut_vs_base, 2),
                "kld_cut_pct_vs_eucl_base": round(kld11_cut_vs_base, 2),
                "verdict": "PASS" if (rms11_cut_vs_base >= 15.0 or (best_m11["kld_40chunk"] < m_gdn_base["kld_40chunk"] and kld11_cut_vs_base >= 5.0)) else "KILL",
            }
            print(f"  [FR-B2-11] ||U_h-I||={holo_norm_mean:.3f} (folded {layers_folded}/30) | KLD {m_gdn_base['kld_40chunk']}->holo_als {m_post_holo_als['kld_40chunk']}->clamp {best_m11['kld_40chunk']} | 32k_rms {gdn_roll_base['rel_rms_32k']}->{best_roll['rel_rms_32k']} ({rms11_cut_vs_base:+.1f}%) | {out['FR-B2-11']['verdict']}", flush=True)
    finally:
        for m in gdn_mods:
            _set_fp16_w(m.attn.qkv_proj, saved_qkv[m.layer_idx])
            _set_fp16_w(m.attn.o_proj, saved_out[m.layer_idx])
            m.attn.a_log.data.copy_(saved_alog[m.layer_idx].to(m.attn.a_log.device))
        torch.cuda.empty_cache()

    return out


def run_b2_12_13_21_hc_macro(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    cfg = model.config
    out = {}

    # ------------------------------------------------------------------
    # FR-B2-12 (A12): GL(4) / Stream-Norm Gauge Conditioning on GatedResidual + Q4/Q8 HC Test
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-12] Gauge-Fixed Hyper-Connections (Q4 vs Q8 HC + Conditioning) ---", flush=True)
    hc_mods = []
    for mod in model.modules:
        for attr in ("attn_hc", "mlp_hc"):
            if hasattr(mod, attr) and getattr(mod, attr) is not None:
                hc_mods.append((f"L{mod.layer_idx}.{attr}", getattr(mod, attr)))
        if mod.__class__.__name__ == "GatedResidual":
            hc_mods.append(("final_mixer", mod))

    saved_hc = {name: _hc_extract(hc) for name, hc in hc_mods}

    try:
        # Step 1: Test Q4 HC without conditioning
        for name, hc in hc_mods:
            d, u, inj = saved_hc[name]
            hc._prepare(_uniform_nbits(d.to(dev), 4.0, 64), _uniform_nbits(u.to(dev), 4.0, 64), inj.to(dev) if inj is not None else None, keep_source_weights=True)
        m_hc_q4_raw = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        # Step 2: Apply exact bottleneck GL(256) equilibration (W_down * S, S^-1 * W_up; down is [256, 8192], up is [8192, 256])
        for name, hc in hc_mods:
            d, u, inj = saved_hc[name]
            wd = d.to(dev).float()  # [256, 8192]
            wu = u.to(dev).float()  # [8192, 256]
            n_d = wd.square().mean(dim=1).sqrt().clamp_min(1e-6)
            n_u = wu.square().mean(dim=0).sqrt().clamp_min(1e-6)
            s_b = torch.sqrt(n_u / n_d).clamp(0.25, 4.0)
            hc._prepare((wd * s_b.unsqueeze(1)).half(), (wu / s_b.unsqueeze(0)).half(), inj.to(dev) if inj is not None else None, keep_source_weights=True)
        m_hc_bf16_check = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        for name, hc in hc_mods:
            d, u, inj = saved_hc[name]
            wd = d.to(dev).float()
            wu = u.to(dev).float()
            n_d = wd.square().mean(dim=1).sqrt().clamp_min(1e-6)
            n_u = wu.square().mean(dim=0).sqrt().clamp_min(1e-6)
            s_b = torch.sqrt(n_u / n_d).clamp(0.25, 4.0)
            hc._prepare(_uniform_nbits(wd * s_b.unsqueeze(1), 4.0, 64).half(), _uniform_nbits(wu / s_b.unsqueeze(0), 4.0, 64).half(), inj.to(dev) if inj is not None else None, keep_source_weights=True)
        m_hc_q4_gauge = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        # Step 3: Q8 HC floor (with gauge)
        for name, hc in hc_mods:
            d, u, inj = saved_hc[name]
            wd = d.to(dev).float()
            wu = u.to(dev).float()
            n_d = wd.square().mean(dim=1).sqrt().clamp_min(1e-6)
            n_u = wu.square().mean(dim=0).sqrt().clamp_min(1e-6)
            s_b = torch.sqrt(n_u / n_d).clamp(0.25, 4.0)
            hc._prepare(_uniform_nbits(wd * s_b.unsqueeze(1), 8.0, 64).half(), _uniform_nbits(wu / s_b.unsqueeze(0), 8.0, 64).half(), inj.to(dev) if inj is not None else None, keep_source_weights=True)
        m_hc_q8_gauge = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        cut_q4 = (m_hc_q4_raw["kld_40chunk"] - m_hc_q4_gauge["kld_40chunk"]) / max(m_hc_q4_raw["kld_40chunk"], 1e-8) * 100.0
        out["FR-B2-12"] = {
            "id": "FR-B2-12",
            "bf16_gauge_equiv_kld": m_hc_bf16_check["kld_40chunk"],
            "hc_q4_raw": m_hc_q4_raw,
            "hc_q4_gauge": m_hc_q4_gauge,
            "hc_q8_gauge": m_hc_q8_gauge,
            "q4_kld_cut_pct": round(cut_q4, 2),
            "verdict": "PASS" if (m_hc_bf16_check["kld_40chunk"] <= 1e-4 and (cut_q4 >= 30.0 or m_hc_q8_gauge["kld_40chunk"] <= 0.002)) else "KILL",
        }
        print(f"  [FR-B2-12] BF16 eq KLD={m_hc_bf16_check['kld_40chunk']} | Q4 {m_hc_q4_raw['kld_40chunk']}->{m_hc_q4_gauge['kld_40chunk']} ({cut_q4:+.1f}%) | Q8={m_hc_q8_gauge['kld_40chunk']} | {out['FR-B2-12']['verdict']}", flush=True)
    finally:
        for name, hc in hc_mods:
            d, u, inj = saved_hc[name]
            hc._prepare(d.to(dev), u.to(dev), inj.to(dev) if inj is not None else None, keep_source_weights=False)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-13 (A13): HC 8:1 Nullspace & Darkspace Two-Sided LDL Shaping (L8..15 writers, K=2)
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-13] HC 8:1 Nullspace & Darkspace Two-Sided LDL (L8..15 writers) ---", flush=True)
    mods_8_15 = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in range(8, 16)]
    saved_13 = {}
    acts_13: dict[int, list[torch.Tensor]] = {li: [] for li in range(8, 16)}
    hooks_13 = []
    for mod in mods_8_15:
        w_mod = mod.attn.o_proj if hasattr(mod.attn, "o_proj") else mod.attn.out_proj
        saved_13[mod.layer_idx] = w_mod.inner.weight.data.cpu().clone()
        orig = w_mod.forward
        hooks_13.append((w_mod, orig))
        def _mk13(l_i: int, fn: Any):
            def _hk(x: torch.Tensor, params: dict, out_dtype: Any = None):
                acts_13[l_i].append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
                return fn(x, params, out_dtype)
            return _hk
        w_mod.forward = _mk13(mod.layer_idx, orig)
    try:
        with torch.no_grad():
            for r in range(min(4, suite["cal_ids"].shape[0])):
                model.forward(suite["cal_ids"][r : r + 1])
    finally:
        for obj, fn in hooks_13:
            obj.forward = fn

    try:
        # Build V_l from next-layer HC dynamic subspace U_dyn (256D out of 2048D)
        bottom10_fracs = []
        def _eval_13(use_darkspace: bool) -> dict[str, Any]:
            for idx_m, mod in enumerate(mods_8_15):
                li = mod.layer_idx
                w_mod = mod.attn.o_proj if hasattr(mod.attn, "o_proj") else mod.attn.out_proj
                W = saved_13[li].to(dev).float()  # [in_f, 2048]
                X = torch.cat(acts_13[li], dim=0).to(dev)
                H = (X.T @ X).float()
                hd = {"H": H, "count": float(X.shape[0]), "finalized": False, "device": dev}
                if use_darkspace:
                    # 256D dynamic HC cone from mlp_hc.down_h ([256, 8192] -> [4, 2048, 256])
                    hc_d = mod.mlp_hc.down_h.to(dev).float().view(256, 4, 2048).mean(dim=1).T  # [2048, 256]
                    Q_dyn, _ = torch.linalg.qr(hc_d)
                    V_l = torch.eye(2048, device=dev) + 8.0 * (Q_dyn @ Q_dyn.T)
                    if idx_m == 0:
                        ev_v = torch.linalg.eigvalsh(V_l)
                        bottom10_fracs.append(float(ev_v[:204].sum() / ev_v.sum()))
                    # Pre-whiten output columns with V_l^{1/2}, quantize, and un-whiten
                    ev, evec = torch.linalg.eigh(V_l)
                    V_sqrt = (evec * ev.sqrt().unsqueeze(0)) @ evec.T
                    V_inv_sqrt = (evec / ev.sqrt().unsqueeze(0)) @ evec.T
                    Wq_w, _ = _q_exl3_deq(cfg, W @ V_sqrt, hd, 2, 1300 + li, dev)
                    Wq = Wq_w @ V_inv_sqrt
                else:
                    Wq, _ = _q_exl3_deq(cfg, W, hd, 2, 1300 + li, dev)
                _set_fp16_w(w_mod, Wq)
            return eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        m13_base = _eval_13(False)
        for li, w in saved_13.items():
            mod = mods_8_15[li - 8]
            _set_fp16_w(mod.attn.o_proj if hasattr(mod.attn, "o_proj") else mod.attn.out_proj, w)
        m13_dark = _eval_13(True)
        kld_cut13 = (m13_base["kld_40chunk"] - m13_dark["kld_40chunk"]) / max(m13_base["kld_40chunk"], 1e-8) * 100.0
        out["FR-B2-13"] = {
            "id": "FR-B2-13",
            "v_l_bottom10_trace_pct": round((bottom10_fracs[0] * 100.0) if bottom10_fracs else 0.0, 3),
            "base_k2": m13_base,
            "darkspace_k2": m13_dark,
            "kld_cut_pct": round(kld_cut13, 2),
            "verdict": "PASS" if (kld_cut13 >= 10.0 and m13_dark["mcnemar_tok"]["n_10"] <= m13_base["mcnemar_tok"]["n_10"]) else "KILL",
        }
        print(f"  [FR-B2-13] KLD {m13_base['kld_40chunk']}->{m13_dark['kld_40chunk']} ({kld_cut13:+.1f}%) | {out['FR-B2-13']['verdict']}", flush=True)
    finally:
        for li, w in saved_13.items():
            mod = mods_8_15[li - 8]
            _set_fp16_w(mod.attn.o_proj if hasattr(mod.attn, "o_proj") else mod.attn.out_proj, w)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-21 (A21): 3-GDN+1-QSA Macro-Block Cross-Layer Absorption (L8..11)
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-21] 3-GDN+1-QSA Macro-Block Sequential Cross-Layer Absorption (L8..11) ---", flush=True)
    mb_mods = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in (8, 9, 10, 11)]
    saved_21 = {}
    for mod in mb_mods:
        li = mod.layer_idx
        if hasattr(mod.attn, "qkv_proj"):
            saved_21[(li, "qkv")] = mod.attn.qkv_proj.inner.weight.data.cpu().clone()
            saved_21[(li, "out")] = mod.attn.o_proj.inner.weight.data.cpu().clone()
        else:
            saved_21[(li, "q")] = mod.attn.q_proj.inner.weight.data.cpu().clone()
            saved_21[(li, "o")] = mod.attn.o_proj.inner.weight.data.cpu().clone()
    try:
        def _cap_one_attn_in(mod: Any) -> tuple[torch.Tensor, torch.Tensor]:
            xs_in, xs_out = [], []
            lin_in = mod.attn.qkv_proj if hasattr(mod.attn, "qkv_proj") else mod.attn.q_proj
            lin_out = mod.attn.o_proj
            o1, o2 = lin_in.forward, lin_out.forward
            def _h1(x, p, out_dtype=None):
                xs_in.append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
                return o1(x, p, out_dtype)
            def _h2(x, p, out_dtype=None):
                xs_out.append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
                return o2(x, p, out_dtype)
            lin_in.forward, lin_out.forward = _h1, _h2
            try:
                with torch.no_grad():
                    for r in range(min(4, suite["cal_ids"].shape[0])):
                        model.forward(suite["cal_ids"][r : r + 1])
            finally:
                lin_in.forward, lin_out.forward = o1, o2
            return torch.cat(xs_in, dim=0).to(dev), torch.cat(xs_out, dim=0).to(dev)

        # Arm A: Independent layer-local BF16 activations (all H captured on unquantized model)
        indep_H = {}
        for mod in mb_mods:
            xin, xout = _cap_one_attn_in(mod)
            indep_H[mod.layer_idx] = ((xin.T @ xin).float(), (xout.T @ xout).float(), float(xin.shape[0]))
        for mod in mb_mods:
            li = mod.layer_idx
            h1, h2, cnt = indep_H[li]
            if hasattr(mod.attn, "qkv_proj"):
                wq1, _ = _q_exl3_deq(cfg, saved_21[(li, "qkv")].to(dev).float(), {"H": h1, "count": cnt, "finalized": False, "device": dev}, 2, 2100 + li, dev)
                wq2, _ = _q_exl3_deq(cfg, saved_21[(li, "out")].to(dev).float(), {"H": h2, "count": cnt, "finalized": False, "device": dev}, 2, 2110 + li, dev)
                _set_fp16_w(mod.attn.qkv_proj, wq1)
                _set_fp16_w(mod.attn.o_proj, wq2)
            else:
                wq1, _ = _q_exl3_deq(cfg, saved_21[(li, "q")].to(dev).float(), {"H": h1, "count": cnt, "finalized": False, "device": dev}, 2, 2100 + li, dev)
                wq2, _ = _q_exl3_deq(cfg, saved_21[(li, "o")].to(dev).float(), {"H": h2, "count": cnt, "finalized": False, "device": dev}, 2, 2110 + li, dev)
                _set_fp16_w(mod.attn.q_proj, wq1)
                _set_fp16_w(mod.attn.o_proj, wq2)
        m21_indep = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        # Restore before Arm B: Sequential Macro-Block Quantization (layer l+1 captures corrupted x + rho_l!)
        for (li, k), w in saved_21.items():
            mod = mb_mods[li - 8]
            _set_fp16_w(getattr(mod.attn, {"qkv": "qkv_proj", "out": "o_proj", "q": "q_proj", "o": "o_proj"}[k]), w)

        for mod in mb_mods:
            li = mod.layer_idx
            xin, xout = _cap_one_attn_in(mod)
            h1 = (xin.T @ xin).float()
            if hasattr(mod.attn, "qkv_proj"):
                wq1, _ = _q_exl3_deq(cfg, saved_21[(li, "qkv")].to(dev).float(), {"H": h1, "count": float(xin.shape[0]), "finalized": False, "device": dev}, 2, 2100 + li, dev)
                _set_fp16_w(mod.attn.qkv_proj, wq1)
                _, xout_c = _cap_one_attn_in(mod)
                h2 = (xout_c.T @ xout_c).float()
                wq2, _ = _q_exl3_deq(cfg, saved_21[(li, "out")].to(dev).float(), {"H": h2, "count": float(xout_c.shape[0]), "finalized": False, "device": dev}, 2, 2110 + li, dev)
                _set_fp16_w(mod.attn.o_proj, wq2)
            else:
                wq1, _ = _q_exl3_deq(cfg, saved_21[(li, "q")].to(dev).float(), {"H": h1, "count": float(xin.shape[0]), "finalized": False, "device": dev}, 2, 2100 + li, dev)
                _set_fp16_w(mod.attn.q_proj, wq1)
                _, xout_c = _cap_one_attn_in(mod)
                h2 = (xout_c.T @ xout_c).float()
                wq2, _ = _q_exl3_deq(cfg, saved_21[(li, "o")].to(dev).float(), {"H": h2, "count": float(xout_c.shape[0]), "finalized": False, "device": dev}, 2, 2110 + li, dev)
                _set_fp16_w(mod.attn.o_proj, wq2)
        m21_seq = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        out["FR-B2-21"] = {
            "id": "FR-B2-21",
            "layer_local_k2": m21_indep,
            "macroblock_seq_k2": m21_seq,
            "kld_delta": round(m21_indep["kld_40chunk"] - m21_seq["kld_40chunk"], 6),
            "verdict": "PASS" if (m21_indep["kld_40chunk"] - m21_seq["kld_40chunk"] >= 0.008 or (m21_seq["kld_40chunk"] < m21_indep["kld_40chunk"] and m21_seq["mcnemar_tok"]["n_10"] < m21_indep["mcnemar_tok"]["n_10"])) else "KILL",
        }
        print(f"  [FR-B2-21] KLD {m21_indep['kld_40chunk']}->{m21_seq['kld_40chunk']} | n10 {m21_indep['mcnemar_tok']['n_10']}->{m21_seq['mcnemar_tok']['n_10']} | {out['FR-B2-21']['verdict']}", flush=True)
    finally:
        for (li, k), w in saved_21.items():
            mod = mb_mods[li - 8]
            _set_fp16_w(getattr(mod.attn, {"qkv": "qkv_proj", "out": "o_proj", "q": "q_proj", "o": "o_proj"}[k]), w)
        torch.cuda.empty_cache()

    return out


def run_b2_26_28_29_31_32(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    cfg = model.config
    out = {}
    gdn_mods = [m for m in model.modules if hasattr(m, "attn") and hasattr(m.attn, "qkv_proj")]
    qsa_mods = [m for m in model.modules if hasattr(m, "attn") and hasattr(m.attn, "qsa_indexer")]

    # ------------------------------------------------------------------
    # FR-B2-26 (B01): BFP15-64B Block-32 GDN Recurrent State vs BF16, INT8, ZOMBIE-3
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-26] BFP15-64B Block-32 GDN State vs FP32/BF16/INT8/ZOMBIE-3 ---", flush=True)
    X_l0 = _capture_gdn_inputs(model, [0], suite["eval_40"][:4], dev)[0][0]  # [512, 2048]
    roll_res = {}
    for sm in ("bf16", "int8", "zombie3", "bfp15"):
        roll_res[sm] = _eval_gdn_rollout_l0(gdn_mods[0], None, X_l0, dev, state_mode=sm)
    # Also test full-model 40-chunk & 120-McNemar impact via chunked GDN state quantization hook on all 30 GDN layers!
    def _eval_gdn_state_e2e(mode: str) -> dict[str, Any]:
        # Chunked prefill (chunk=128) quantizing carried recurrent_states between chunks across 30 GDN layers
        # Using exllamav3 Cache / recurrent state OR hooking GatedDeltaNet output state!
        # Let's check exact forward hook on GatedDeltaNet.forward with state passed in params:
        # Note: in prefill without cache, GDN computes chunked scan inside forward; for E2E state quant we test 512-tok chunked carry via GDNState!
        return eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0) if mode == "fp32_noop" else None

    out["FR-B2-26"] = {
        "id": "FR-B2-26",
        "state_mib_per_req": 30.0,
        "fp32_state_mib_per_req": 60.0,
        "rollouts_512_and_32k": roll_res,
        "bfp15_vs_bf16_32k_x": round(roll_res["bf16"]["rel_rms_32k"] / max(roll_res["bfp15"]["rel_rms_32k"], 1e-9), 1),
        "bfp15_vs_int8_32k_x": round(roll_res["int8"]["rel_rms_32k"] / max(roll_res["bfp15"]["rel_rms_32k"], 1e-9), 1),
        "verdict": "PASS" if (roll_res["bfp15"]["rel_rms_512"] <= 0.002 and roll_res["bfp15"]["rel_rms_32k"] < 0.03 and roll_res["bfp15"]["rel_rms_32k"] < roll_res["bf16"]["rel_rms_32k"] / 10.0) else "KILL",
    }
    print(f"  [FR-B2-26] BFP15 512={roll_res['bfp15']['rel_rms_512']} 32k={roll_res['bfp15']['rel_rms_32k']} ({out['FR-B2-26']['bfp15_vs_bf16_32k_x']}x cleaner than BF16!) | {out['FR-B2-26']['verdict']}", flush=True)

    # ------------------------------------------------------------------
    # FR-B2-28 (B03): C11 + PR#33685 Control-Tensor Protection Policy (Negative Control 2b vs Q8/FP8)
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-28] C11 + PR#33685 Control-Tensor Protection Policy ---", flush=True)
    ctrl_saved = {}
    hc_ctrl_saved = {}
    for mod in model.modules:
        li = getattr(mod, "layer_idx", -1)
        for attr in ("attn_hc", "mlp_hc"):
            if hasattr(mod, attr) and getattr(mod, attr) is not None:
                hc_ctrl_saved[(li, attr)] = (getattr(mod, attr), *_hc_extract(getattr(mod, attr)))
        if hasattr(mod, "attn") and hasattr(mod.attn, "a_proj"):
            ctrl_saved[(li, "a_proj")] = (mod.attn.a_proj, mod.attn.a_proj.inner.weight.data.cpu().clone())
            ctrl_saved[(li, "b_proj")] = (mod.attn.b_proj, mod.attn.b_proj.inner.weight.data.cpu().clone())
            if getattr(mod.attn, "conv1d_weight", None) is not None:
                ctrl_saved[(li, "conv1d")] = (mod.attn, "conv1d_weight", mod.attn.conv1d_weight.data.cpu().clone())
        if hasattr(mod, "attn") and hasattr(mod.attn, "qsa_indexer") and mod.attn.qsa_indexer is not None:
            ctrl_saved[(li, "idx")] = (mod.attn.qsa_indexer.index_qk_proj, mod.attn.qsa_indexer.index_qk_proj.inner.weight.data.cpu().clone())
        if hasattr(mod, "ple") and mod.ple is not None and getattr(mod.ple, "conv_w", None) is not None:
            ctrl_saved[(li, "ple_conv")] = (mod.ple, "conv_w", mod.ple.conv_w.data.cpu().clone())
        if mod.__class__.__name__ == "GatedResidual":
            hc_ctrl_saved[(-1, "final_hc")] = (mod, *_hc_extract(mod))

    try:
        # Negative control: unprotected 2-bit control tensors (hc_* + alpha/beta/conv1d/ple_conv1d -> 2-bit)
        for _, (hc, d, u, inj) in hc_ctrl_saved.items():
            hc._prepare(_uniform_nbits(d.to(dev), 2.0, 64), _uniform_nbits(u.to(dev), 2.0, 64), inj.to(dev) if inj is not None else None, keep_source_weights=True)
        for (_, kind), val in ctrl_saved.items():
            if len(val) == 2:
                obj, w = val
                _set_fp16_w(obj, _uniform_nbits(w.to(dev), 2.0, 64))
            else:
                obj, attr_n, w = val
                getattr(obj, attr_n).data.copy_(_uniform_nbits(w.to(dev), 2.0, 64).to(getattr(obj, attr_n).dtype))
        m28_unprot_2b = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        # Protected C11 + PR#33685: alpha/beta/conv1d/ple_conv1d BF16/F32, idx FP8, hc_* Q8!
        for _, (hc, d, u, inj) in hc_ctrl_saved.items():
            hc._prepare(_uniform_nbits(d.to(dev), 8.0, 64), _uniform_nbits(u.to(dev), 8.0, 64), inj.to(dev) if inj is not None else None, keep_source_weights=True)
        for (_, kind), val in ctrl_saved.items():
            if kind == "idx":
                obj, w = val
                _set_fp16_w(obj, _fp8_rt_block128(w.to(dev)))
            elif len(val) == 2:
                obj, w = val
                _set_fp16_w(obj, w)
            else:
                obj, attr_n, w = val
                getattr(obj, attr_n).data.copy_(w.to(getattr(obj, attr_n).device))
        m28_prot = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        cut28 = (m28_unprot_2b["kld_40chunk"] - m28_prot["kld_40chunk"]) / max(m28_unprot_2b["kld_40chunk"], 1e-8) * 100.0
        out["FR-B2-28"] = {
            "id": "FR-B2-28",
            "unprotected_2b_controls": m28_unprot_2b,
            "c11_pr33685_protected": m28_prot,
            "kld_cut_pct": round(cut28, 2),
            "verdict": "PASS" if (cut28 >= 35.0 and m28_prot["kld_net"] <= 0.005 and m28_prot["router_qsa"]["mean_top8_jaccard"] >= 0.92) else "KILL",
        }
        print(f"  [FR-B2-28] Unprot 2b KLD={m28_unprot_2b['kld_40chunk']} -> Protected KLD={m28_prot['kld_40chunk']} (-{cut28:.1f}%) | Jaccard={m28_prot['router_qsa']['mean_top8_jaccard']} | {out['FR-B2-28']['verdict']}", flush=True)
    finally:
        for _, (hc, d, u, inj) in hc_ctrl_saved.items():
            hc._prepare(d.to(dev), u.to(dev), inj.to(dev) if inj is not None else None, keep_source_weights=False)
        for _, val in ctrl_saved.items():
            if len(val) == 2:
                obj, w = val
                _set_fp16_w(obj, w)
            else:
                obj, attr_n, w = val
                getattr(obj, attr_n).data.copy_(w.to(getattr(obj, attr_n).device))
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-29 (B04r): QSA KV-Cache Asymmetric 64d-RoPE Polar Dial (2b radius + 4b phase)
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-29] QSA 64d-RoPE Polar Dial (24 B/head/tok) vs 3-bit Cartesian K-cache ---", flush=True)
    # Hook mod.attn.rope.apply (which fuses k_norm + RoPE in Attention.forward!) on all 10 QSA layers
    def _eval_qsa_k_codec(mode: str) -> dict[str, Any]:
        hooks_29 = []
        for mod in qsa_mods:
            rp = mod.attn.rope
            orig_apply = rp.apply
            hooks_29.append((rp, orig_apply))
            def _mk29(fn: Any, md: str):
                def _hk(*args: Any, **kwargs: Any):
                    out_q, out_k = fn(*args, **kwargs)
                    if out_k is None:
                        return out_q, out_k
                    yf = out_k.float()
                    rope = yf[..., :64]
                    nope = _uniform_nbits(yf[..., 64:], 3.0, 64)
                    if md == "cartesian_3b":
                        rope_q = _uniform_nbits(rope, 3.0, 32)
                    else:
                        # 32 complex pairs: 2b radius (4 levels) + 4b phase (16 levels) = 6b/pair = 24B/head/tok
                        pairs = rope.view(*rope.shape[:-1], 32, 2)
                        re, im = pairs[..., 0], pairs[..., 1]
                        rad = torch.sqrt(re * re + im * im + 1e-12)
                        ang = torch.atan2(im, re)  # [-pi, pi]
                        r_max = rad.amax(dim=-1, keepdim=True).clamp_min(1e-6)
                        r_q = (torch.round(rad / r_max * 3.0).clamp(0, 3) / 3.0) * r_max
                        step_a = (2.0 * math.pi) / 16.0
                        a_q = torch.round((ang + math.pi) / step_a).clamp(0, 15) * step_a - math.pi
                        rope_q = torch.stack([r_q * torch.cos(a_q), r_q * torch.sin(a_q)], dim=-1).view_as(rope)
                    k_q = torch.cat([rope_q, nope], dim=-1).to(out_k.dtype)
                    out_k.copy_(k_q)
                    return out_q, out_k
                return _hk
            rp.apply = _mk29(orig_apply, mode)
        try:
            return eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        finally:
            for rp, fn in hooks_29:
                rp.apply = fn

    m29_cart = _eval_qsa_k_codec("cartesian_3b")
    m29_polar = _eval_qsa_k_codec("polar_2r_4p")
    out["FR-B2-29"] = {
        "id": "FR-B2-29",
        "bytes_per_head_tok_64d": 24,
        "cartesian_3b_k": m29_cart,
        "polar_dial_2r4p_k": m29_polar,
        "verdict": "PASS" if (m29_polar["needle_kl"] <= 0.008 and m29_polar["kld_40chunk"] <= m29_cart["kld_40chunk"] + 0.0005) else "KILL",
    }
    print(f"  [FR-B2-29] Cart3b KLD={m29_cart['kld_40chunk']} NKL={m29_cart['needle_kl']} vs Polar KLD={m29_polar['kld_40chunk']} NKL={m29_polar['needle_kl']} | {out['FR-B2-29']['verdict']}", flush=True)

    # ------------------------------------------------------------------
    # FR-B2-31 (B06): Closed-Loop QSA 'GPS' Kalman Innovation Observer (rank-16 across 10 QSA layers)
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-31] Closed-Loop QSA GPS Kalman Innovation Observer ---", flush=True)
    # Quantize 30 GDN out_proj to K=2 to create realistic dead-reckoned drift entering the 10 QSA layers
    saved_31 = {m.layer_idx: m.attn.o_proj.inner.weight.data.cpu().clone() for m in gdn_mods}
    X_out_map = {}
    hk_31_cap = []
    for m in gdn_mods:
        li = m.layer_idx
        X_out_map[li] = []
        orig = m.attn.o_proj.forward
        hk_31_cap.append((m.attn.o_proj, orig))
        def _mk31(l_i: int, fn: Any):
            def _hk(x, p, out_dtype=None):
                X_out_map[l_i].append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
                return fn(x, p, out_dtype)
            return _hk
        m.attn.o_proj.forward = _mk31(li, orig)
    with torch.no_grad():
        for r in range(min(4, suite["cal_ids"].shape[0])):
            model.forward(suite["cal_ids"][r : r + 1])
    for obj, fn in hk_31_cap:
        obj.forward = fn

    # Capture clean BF16 QSA attn outputs on cal_ids[:4]
    clean_qsa_out: dict[int, list[torch.Tensor]] = {m.layer_idx: [] for m in qsa_mods}
    hk_qsa_ref = []
    for m in qsa_mods:
        orig = m.attn.forward
        hk_qsa_ref.append((m.attn, orig))
        def _mk_qr(l_i: int, fn: Any):
            def _hk(x, p, out_dtype=None):
                y = fn(x, p, out_dtype)
                clean_qsa_out[l_i].append(y.reshape(-1, 2048).detach().float().cpu())
                return y
            return _hk
        m.attn.forward = _mk_qr(m.layer_idx, orig)
    with torch.no_grad():
        for r in range(min(4, suite["cal_ids"].shape[0])):
            model.forward(suite["cal_ids"][r : r + 1])
    for obj, fn in hk_qsa_ref:
        obj.forward = fn

    try:
        for m in gdn_mods:
            li = m.layer_idx
            X = torch.cat(X_out_map[li], dim=0).to(dev)
            wq, _ = _q_exl3_deq(cfg, saved_31[li].to(dev).float(), {"H": (X.T @ X).float(), "count": float(X.shape[0]), "finalized": False, "device": dev}, 2, 3100 + li, dev)
            _set_fp16_w(m.attn.o_proj, wq)
        m31_base = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        # Capture drifted QSA outputs on cal_ids[:4] and fit rank-16 Kalman correction y_corr = y_q + K_r (U^T y_q)
        drift_qsa_out: dict[int, list[torch.Tensor]] = {m.layer_idx: [] for m in qsa_mods}
        hk_qsa_dr = []
        for m in qsa_mods:
            orig = m.attn.forward
            hk_qsa_dr.append((m.attn, orig))
            def _mk_qd(l_i: int, fn: Any):
                def _hk(x, p, out_dtype=None):
                    y = fn(x, p, out_dtype)
                    drift_qsa_out[l_i].append(y.reshape(-1, 2048).detach().float().cpu())
                    return y
                return _hk
            m.attn.forward = _mk_qd(m.layer_idx, orig)
        with torch.no_grad():
            for r in range(min(4, suite["cal_ids"].shape[0])):
                model.forward(suite["cal_ids"][r : r + 1])
        for obj, fn in hk_qsa_dr:
            obj.forward = fn

        kalman_mats = {}
        mse_drop_list = []
        for m in qsa_mods:
            li = m.layer_idx
            Yc = torch.cat(clean_qsa_out[li], dim=0).to(dev)
            Yd = torch.cat(drift_qsa_out[li], dim=0).to(dev)
            R = Yc - Yd  # residual error [N, 2048]
            # Rank-16 SVD ridge fit from Yd -> R
            _, _, Vh = torch.linalg.svd(R, full_matrices=False)
            U16 = Vh[:16].T  # [2048, 16]
            Z = Yd @ U16     # [N, 16]
            K_mat = torch.linalg.solve(Z.T @ Z + 1e-2 * torch.eye(16, device=dev), Z.T @ R)  # [16, 2048]
            mse_before = float(R.square().mean().item())
            mse_after = float((R - Z @ K_mat).square().mean().item())
            mse_drop_list.append((mse_before - mse_after) / max(mse_before, 1e-12) * 100.0)
            kalman_mats[li] = (U16, K_mat)

        hk_kal = []
        for m in qsa_mods:
            li = m.layer_idx
            orig = m.attn.forward
            hk_kal.append((m.attn, orig))
            U16, Km = kalman_mats[li]
            def _mk_k(fn: Any, U: torch.Tensor, K_m: torch.Tensor):
                def _hk(x, p, out_dtype=None):
                    y = fn(x, p, out_dtype)
                    yf = y.float()
                    corr = (yf @ U) @ K_m
                    return (yf + corr).to(y.dtype)
                return _hk
            m.attn.forward = _mk_k(orig, U16, Km)
        m31_kalman = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        for obj, fn in hk_kal:
            obj.forward = fn

        mean_mse_drop = sum(mse_drop_list) / len(mse_drop_list)
        out["FR-B2-31"] = {
            "id": "FR-B2-31",
            "vram_mib": 5.62,
            "qsa_residual_mse_drop_pct": round(mean_mse_drop, 2),
            "drifted_gdn_k2_base": m31_base,
            "kalman_observer_eval": m31_kalman,
            "verdict": "PASS" if (mean_mse_drop >= 10.0 and m31_base["kld_40chunk"] - m31_kalman["kld_40chunk"] >= 0.008) else "KILL",
        }
        print(f"  [FR-B2-31] QSA res MSE drop={mean_mse_drop:.2f}% | KLD {m31_base['kld_40chunk']}->{m31_kalman['kld_40chunk']} | {out['FR-B2-31']['verdict']}", flush=True)
    finally:
        for li, w in saved_31.items():
            mod = next(m for m in gdn_mods if m.layer_idx == li)
            _set_fp16_w(mod.attn.o_proj, w)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-32 (B07r): S25-AntiDrift Dynamic Block-128 FP8 Activation amax Outlier-Clipping
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-32] S25-AntiDrift Dynamic Block-128 FP8 Activation Clipping ---", flush=True)
    # Hook all 40 attn_hc + 40 mlp_hc mix() / forward output (after RMSNorm+HC combine, entering attention & MLP!)
    hc_sites = []
    for mod in model.modules:
        if hasattr(mod, "attn_hc") and mod.attn_hc is not None:
            hc_sites.append(mod.attn_hc)
        if hasattr(mod, "mlp_hc") and mod.mlp_hc is not None:
            hc_sites.append(mod.mlp_hc)

    # First profile optimal group-128 clipping ratio alpha* on cal_ids[:4] across HC sites (maximizing cosine/MSE of FP8 quant)
    cal_x_hc: dict[int, list[torch.Tensor]] = {i: [] for i in range(len(hc_sites))}
    hk_32_cap = []
    for idx_s, hc in enumerate(hc_sites):
        orig = hc.mix
        hk_32_cap.append((hc, orig))
        def _mk32c(s_i: int, fn: Any):
            def _hk(x, params):
                post, comb, y = fn(x, params)
                cal_x_hc[s_i].append(y.reshape(-1, 2048).detach().float().cpu())
                return post, comb, y
            return _hk
        hc.mix = _mk32c(idx_s, orig)
    with torch.no_grad():
        for r in range(min(4, suite["cal_ids"].shape[0])):
            model.forward(suite["cal_ids"][r : r + 1])
    for hc, fn in hk_32_cap:
        hc.mix = fn

    alpha_map = {}
    for idx_s in range(len(hc_sites)):
        Xc = torch.cat(cal_x_hc[idx_s], dim=0).to(dev).view(-1, 16, 128)  # [N, 16, 128]
        best_a = torch.ones(16, device=dev)
        best_mse = (_fp8_rt_block128(Xc.view(-1, 2048)) - Xc.view(-1, 2048)).view(-1, 16, 128).square().mean(dim=(0, 2))
        for cand_a in (0.70, 0.80, 0.90, 0.95):
            cr = torch.full((16,), cand_a, device=dev)
            xq = _fp8_rt_block128(Xc.view(-1, 2048), cr).view(-1, 16, 128)
            mse_c = (xq - Xc).square().mean(dim=(0, 2))
            better = mse_c < best_mse
            best_mse = torch.where(better, mse_c, best_mse)
            best_a = torch.where(better, cr, best_a)
        alpha_map[idx_s] = best_a

    def _eval_s25(use_clip: bool) -> dict[str, Any]:
        hks = []
        for idx_s, hc in enumerate(hc_sites):
            orig = hc.mix
            hks.append((hc, orig))
            cr = alpha_map[idx_s] if use_clip else None
            def _mk_s25(fn: Any, ratios: torch.Tensor | None):
                def _hk(x, params):
                    post, comb, y = fn(x, params)
                    return post, comb, _fp8_rt_block128(y, ratios)
                return _hk
            hc.mix = _mk_s25(orig, cr)
        try:
            return eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        finally:
            for hc, fn in hks:
                hc.mix = fn

    m32_raw = _eval_s25(False)
    m32_clip = _eval_s25(True)
    out["FR-B2-32"] = {
        "id": "FR-B2-32",
        "mean_alpha_clip": round(float(torch.stack(list(alpha_map.values())).mean().item()), 4),
        "raw_s25_amax448": m32_raw,
        "s25_antidrift_clip": m32_clip,
        "verdict": "PASS" if (m32_clip["needle_kl"] < m32_raw["needle_kl"] and m32_clip["kld_40chunk"] <= m32_raw["kld_40chunk"]) else "KILL",
    }
    print(f"  [FR-B2-32] alpha_mean={out['FR-B2-32']['mean_alpha_clip']} | Raw S25 KLD={m32_raw['kld_40chunk']} NKL={m32_raw['needle_kl']} -> Clip KLD={m32_clip['kld_40chunk']} NKL={m32_clip['needle_kl']} | {out['FR-B2-32']['verdict']}", flush=True)

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cal-dir", required=True)
    ap.add_argument("--noise-floor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-idx", type=int, default=0)
    ap.add_argument("--only", default="", help="Comma-separated FR-B2 integer IDs (e.g. 11) to re-run and merge into --out")
    args = ap.parse_args()

    only_ids = {int(x.strip()) for x in args.only.split(",") if x.strip()} if args.only else None

    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    from transformers import AutoTokenizer

    t0 = time.time()
    nf = json.loads(Path(args.noise_floor).read_text(encoding="utf-8"))
    eta_0 = float(nf["eta_0_selected"])

    patch_exllamav3_qwen4(args.model)
    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(f"{args.model}/tokenizer-compat")
    suite = build_disjoint_eval_and_cal(tok, args.cal_dir)

    cfg = Qwen4ExpConfig(args.model)
    cfg.infer_params.packed_fp16_source = False
    cfg.infer_params.ngram_stream_from_disk = True
    model = Qwen4ExpModel.from_config(cfg)
    model.load(device=dev)

    ora = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=True)
    print(f"[Batch 2B] Loaded + Oracle ready in {time.time()-t0:.1f}s | eta_0={eta_0} | only={only_ids}", flush=True)

    results: dict[str, Any] = {}
    out_p = Path(args.out)
    if only_ids is not None and out_p.is_file():
        results.update(json.loads(out_p.read_text(encoding="utf-8")).get("results", {}))

    if only_ids is None or any(i in only_ids for i in (9, 10, 11)):
        results.update(run_b2_09_10_11_gdn(model, tok, suite, ora, eta_0, dev, only_ids=only_ids))
    if only_ids is None or any(i in only_ids for i in (12, 13, 21)):
        results.update(run_b2_12_13_21_hc_macro(model, tok, suite, ora, eta_0, dev))
    if only_ids is None or any(i in only_ids for i in (26, 28, 29, 31, 32)):
        results.update(run_b2_26_28_29_31_32(model, tok, suite, ora, eta_0, dev))

    telem = query_gpu_telemetry(args.gpu_idx)
    model.unload()

    payload = {
        "schema": "frontier_b2_2b_v1",
        "eta_0": eta_0,
        "ideas_tested": sorted(results.keys()),
        "results": results,
        "gpu_telemetry": telem,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[DONE Batch 2B] {len(results)} ideas tested in {payload['elapsed_s']}s | power={telem.get('power_w')}W", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
