#!/usr/bin/env python3
"""
Stage-2 Batch 2A: 13 Zero-Runtime-Cost Converter & Calibration Ideas
  FR-B2-01, 02, 03, 04, 05, 06, 08, 15, 16, 19, 27, 30, 33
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


def _get_w(lin: Any, dev: torch.device) -> torch.Tensor:
    w = lin.inner.get_weight_tensor() if hasattr(lin.inner, "get_weight_tensor") else None
    if w is None:
        w = lin.inner.dequant_weight(dev)
    return w.detach().float()


def _set_fp16_w(lin: Any, w_new: torch.Tensor) -> None:
    from exllamav3.modules.quant import LinearFP16Packed
    assert not isinstance(lin.inner, LinearFP16Packed), "LinearFP16Packed cannot be mutated in place; disable packed_fp16_source"
    lin.inner.weight.data.copy_(w_new.to(dtype=lin.inner.weight.dtype, device=lin.inner.weight.device))


def _q_exl3_deq(cfg: Any, w: torch.Tensor, H_d: dict[str, Any], K: int, seed: int, dev: torch.device,
                shared_in: dict[str, Any] | None = None) -> tuple[torch.Tensor, float]:
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    qa = {
        "K": K, "seed": seed, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True,
        "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True,
        "devices": [dev], "device_ratios": None,
    }
    if shared_in is not None:
        qa["shared_in"] = shared_in
    if not H_d.get("finalized", False):
        H_d = {**H_d, "H": H_d["H"].clone()}
    wq, proxy_err, _ = quantize_exl3(w.float().to(dev).clone(), H_d, qa, True)
    return wq.float(), float(proxy_err)


def _q_exl3_batch_deq(cfg: Any, mats_cpu_half: list[torch.Tensor], hdatas: list[dict[str, Any]],
                      K: int, seeds: list[int], dev: torch.device,
                      shared_in: dict[str, Any] | None = None) -> tuple[list[torch.Tensor], float]:
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch

    if hdatas and all(hd is hdatas[0] for hd in hdatas):
        if not hdatas[0].get("finalized", False):
            hd0 = {**hdatas[0], "H": hdatas[0]["H"].clone()}
            hdatas = [hd0] * len(hdatas)
    else:
        hdatas = [{**hd, "H": hd["H"].clone()} if not hd.get("finalized", False) else hd for hd in hdatas]

    qas = []
    for s in seeds:
        qa = {
            "K": K, "seed": s, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True,
            "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True,
            "devices": [dev], "device_ratios": None,
        }
        if shared_in is not None:
            qa["shared_in"] = shared_in
        qas.append(qa)
    res = quantize_exl3_batch(list(mats_cpu_half), hdatas, qas)
    in_f, out_f = mats_cpu_half[0].shape
    out_w, errs = [], []
    for pe, tens in res:
        errs.append(float(pe))
        lin_q = LinearEXL3(
            cfg, in_f, out_f,
            suh=tens["suh"].to(dev), svh=tens["svh"].to(dev),
            trellis=tens["trellis"].to(dev), mcg=tens["mcg"].to(dev),
            out_dtype=torch.half,
        )
        out_w.append(lin_q.get_weight_tensor().float())
    return out_w, sum(errs) / max(1, len(errs))


def _compute_shared_rms_from_list(gu_weights: list[tuple[torch.Tensor, torch.Tensor]], dev: torch.device) -> torch.Tensor:
    hidden = gu_weights[0][0].shape[0]
    row_sq = torch.zeros((hidden,), dtype=torch.float64, device=dev)
    for gw_c, uw_c in gu_weights:
        for wc in (gw_c, uw_c):
            W = wc.to(dev, dtype=torch.float32)
            osc = W.square().mean(dim=0, keepdim=True).sqrt()
            m = osc.mean().item()
            if m > 1e-30:
                osc = (osc / m).clamp_min(1e-30)
                W_os = W / osc
            else:
                W_os = W
            row_sq += W_os.square().mean(dim=1, dtype=torch.float64)
    srms = (row_sq / float(2 * len(gu_weights))).sqrt().float().view(hidden, 1).contiguous()
    srms[srms.abs() < 1e-30] = 0.1
    return srms


def _capture_layer_inputs(model: Any, layer_indices: list[int], cal_ids: torch.Tensor, dev: torch.device) -> dict[int, torch.Tensor]:
    acts: dict[int, list[torch.Tensor]] = {li: [] for li in layer_indices}
    hooks = []
    for mod in model.modules:
        li = getattr(mod, "layer_idx", -1)
        if li in acts:
            mlp = mod.mlp
            orig = mlp.forward
            hooks.append((mlp, orig))

            def _mk(l_idx: int, fn: Any):
                def _hk(x: torch.Tensor, params: dict, out_dtype: Any = None):
                    acts[l_idx].append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
                    return fn(x, params, out_dtype)
                return _hk

            mlp.forward = _mk(li, orig)
    try:
        with torch.no_grad():
            for r in range(min(8, cal_ids.shape[0])):
                model.forward(cal_ids[r : r + 1])
    finally:
        for mlp, orig in hooks:
            mlp.forward = orig
    return {li: torch.cat(v, dim=0).to(dev) for li, v in acts.items() if v}


def _out_s(X: torch.Tensor, W_ref: torch.Tensor, W_q: torch.Tensor) -> float:
    y_ref = X @ W_ref
    y_q = X @ W_q
    return float(((y_q - y_ref).norm() / y_ref.norm().clamp_min(1e-8)).item())


def run_b2_01_antithetic_swiglu(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    print("\n--- [FR-B2-01] Antithetic Pair-Coupled SwiGLU Trellis (L20 all 256 experts, K=2 shared_gu_in) ---", flush=True)
    from exllamav3.modules.quant.exl3_lib.quantize import finalize_capture_H

    cfg = model.config
    l20 = next(m for m in model.modules if getattr(m, "layer_idx", -1) == 20)
    X_map = _capture_layer_inputs(model, [20], suite["cal_ids"], dev)
    X = X_map[20]  # [4096, 2048]
    X_tr, X_va = X[:3072], X[3072:]
    H_raw = (X_tr.T @ X_tr).float()
    H_d = {"H": H_raw, "count": float(X_tr.shape[0]), "finalized": False, "device": dev}

    saved_g = [l20.mlp.gates[e].inner.weight.data.cpu().clone() for e in range(256)]
    saved_u = [l20.mlp.ups[e].inner.weight.data.cpu().clone() for e in range(256)]
    gu_pairs = [(saved_g[e].half(), saved_u[e].half()) for e in range(256)]
    shared_rms = _compute_shared_rms_from_list(gu_pairs, dev)
    shared_in = {"scale": shared_rms, "g": 0.98}

    # Finalize shared H once (Mia id(H_data) compliant)
    q_fb, H_fin, L_fin, su_fin, H_diag_fin = finalize_capture_H(
        {"H": H_raw.clone(), "count": float(X_tr.shape[0]), "finalized": False},
        {"K": 2, "devices": [dev], "seed": 20001}, False, torch.Generator(device=dev).manual_seed(20001)
    )
    H_data_shared = {
        "H": H_fin.to(dev), "L": L_fin.to(dev), "su": su_fin.to(dev),
        "diag": H_diag_fin.to(dev) if H_diag_fin is not None else None,
        "count": float(X_tr.shape[0]), "finalized": True, "q_fallback": q_fb, "device": dev,
        "dev_cache": {("L", dev.index): L_fin.to(dev), ("H", dev.index): H_fin.to(dev)},
    }

    try:
        # Baseline K=2 independent
        wg_list = [p[0] for p in gu_pairs]
        wu_list = [p[1] for p in gu_pairs]
        seeds_g = [20000 + e * 10 + 1 for e in range(256)]
        seeds_u = [20000 + e * 10 + 2 for e in range(256)]
        wg_q, pe_g = _q_exl3_batch_deq(cfg, wg_list, [H_data_shared] * 256, 2, seeds_g, dev, shared_in=shared_in)
        wu_q, pe_u = _q_exl3_batch_deq(cfg, wu_list, [H_data_shared] * 256, 2, seeds_u, dev, shared_in=shared_in)

        mse_indep, out_s_indep = 0.0, 0.0
        wu_anti_list = []
        for e in range(256):
            wg_f = wg_list[e].to(dev).float()
            wu_f = wu_list[e].to(dev).float()
            dwg = wg_q[e] - wg_f
            g_act = X_tr @ wg_f
            u_act = X_tr @ wu_f
            sig_g = torch.sigmoid(g_act)
            silu_g = g_act * sig_g
            gamma = sig_g * (1.0 + g_act * (1.0 - sig_g)) * u_act
            xdwg = X_tr @ dwg
            rho = ((gamma * silu_g * xdwg * xdwg).mean(dim=0) / ((silu_g * silu_g * xdwg * xdwg).mean(dim=0) + 1e-3)).clamp(-1.5, 1.5)
            wu_anti_list.append((wu_f - dwg * rho.unsqueeze(0)).half().cpu())

            a_ref = F.silu(X_va @ wg_f) * (X_va @ wu_f)
            a_ind = F.silu(X_va @ wg_q[e]) * (X_va @ wu_q[e])
            mse_indep += float((a_ind - a_ref).square().mean().item())
            out_s_indep += _out_s(X_va, wu_f, wu_q[e])

        # Apply baseline L20 K=2 to model
        for e in range(256):
            _set_fp16_w(l20.mlp.gates[e], wg_q[e])
            _set_fp16_w(l20.mlp.ups[e], wu_q[e])
        m_base = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        # Antithetic W_u* quantization (with identical H_data_shared & shared_in)
        wu_anti_q, pe_u_anti = _q_exl3_batch_deq(cfg, wu_anti_list, [H_data_shared] * 256, 2, seeds_u, dev, shared_in=shared_in)
        mse_anti, out_s_anti = 0.0, 0.0
        for e in range(256):
            wg_f = wg_list[e].to(dev).float()
            wu_f = wu_list[e].to(dev).float()
            a_ref = F.silu(X_va @ wg_f) * (X_va @ wu_f)
            a_ant = F.silu(X_va @ wg_q[e]) * (X_va @ wu_anti_q[e])
            mse_anti += float((a_ant - a_ref).square().mean().item())
            out_s_anti += _out_s(X_va, wu_f, wu_anti_q[e])
            _set_fp16_w(l20.mlp.ups[e], wu_anti_q[e])
        m_anti = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        mse_cut_pct = (mse_indep - mse_anti) / max(mse_indep, 1e-12) * 100.0
        res = {
            "id": "FR-B2-01",
            "swiglu_mse_indep": round(mse_indep / 256.0, 6),
            "swiglu_mse_anti": round(mse_anti / 256.0, 6),
            "swiglu_mse_cut_pct": round(mse_cut_pct, 2),
            "proxy_err_base": round((pe_g + pe_u) / 2.0, 6),
            "proxy_err_anti": round((pe_g + pe_u_anti) / 2.0, 6),
            "out_S_base": round(out_s_indep / 256.0, 6),
            "out_S_anti": round(out_s_anti / 256.0, 6),
            "baseline_l20_k2": m_base,
            "antithetic_l20_k2": m_anti,
            "verdict": "PASS" if (mse_cut_pct >= 18.0 and m_anti["kld_40chunk"] <= m_base["kld_40chunk"] - 0.005) else "KILL",
            "kill_reason": f"SwiGLU MSE cut {mse_cut_pct:.2f}% (<18% bar); KLD {m_base['kld_40chunk']} -> {m_anti['kld_40chunk']}",
        }
        print(f"  [FR-B2-01] SwiGLU MSE cut={mse_cut_pct:.2f}% | KLD_40 {m_base['kld_40chunk']}->{m_anti['kld_40chunk']} | verdict={res['verdict']}", flush=True)
        return res
    finally:
        for e in range(256):
            _set_fp16_w(l20.mlp.gates[e], saved_g[e])
            _set_fp16_w(l20.mlp.ups[e], saved_u[e])
        torch.cuda.empty_cache()


def run_b2_02_03_06_lm_head(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    print("\n--- [FR-B2-02, 03, 06] McNemar-Fisher Pullback, Tropical ADMM, Moving Origin (lm_head K=3 EXL3) ---", flush=True)
    cfg = model.config
    lm_mod = model.modules[-1]
    h_list = []
    orig_fn = lm_mod.forward

    def _hk(x: torch.Tensor, *args: Any, **kwargs: Any):
        h_list.append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
        return orig_fn(x, *args, **kwargs)

    lm_mod.forward = _hk
    try:
        with torch.no_grad():
            for r in range(min(8, suite["cal_ids"].shape[0])):
                model.forward(suite["cal_ids"][r : r + 1])
    finally:
        lm_mod.forward = orig_fn

    H_all = torch.cat(h_list, dim=0)  # [4096, 2048]
    H_cal, H_va = H_all[:3072].to(dev), H_all[3072:4096].to(dev)
    W_saved = lm_mod.inner.weight.data.cpu().clone()
    W_ref = W_saved.to(dev).float()  # [2048, 248320]

    with torch.no_grad():
        # Chunk z_cal to avoid holding a 3 GiB [3072, 248320] tensor on GPU alongside model weights
        t16_chunks, top2_v_chunks, top2_i_chunks = [], [], []
        for s0 in range(0, H_cal.shape[0], 512):
            zc = H_cal[s0 : s0 + 512] @ W_ref
            t16_chunks.append(zc.topk(16, dim=-1).values)
            t2c = zc.topk(2, dim=-1)
            top2_v_chunks.append(t2c.values)
            top2_i_chunks.append(t2c.indices)
            del zc
        t16_v = torch.cat(t16_chunks, dim=0)
        top2_vals = torch.cat(top2_v_chunks, dim=0)
        top2_idx = torch.cat(top2_i_chunks, dim=0)
        H_cal64 = H_cal.double()
        H_unif = (H_cal64.T @ H_cal64)
        H_unif = (0.5 * (H_unif + H_unif.T)).float()
        H_unif = H_unif + (1e-3 * float(H_unif.trace().item()) / 2048.0) * torch.eye(2048, device=dev)

    try:
        # Baseline K=3 uniform lm_head
        wq_b, pe_b = _q_exl3_deq(cfg, W_ref, {"H": H_unif.clone(), "count": float(H_cal.shape[0]), "finalized": False, "device": dev}, 3, 600, dev)
        _set_fp16_w(lm_mod, wq_b)
        del wq_b
        torch.cuda.empty_cache()
        m_b = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        outs_b = _out_s(H_va, W_ref, lm_mod.inner.weight.data.to(dev).float())

        # FR-B2-06: Moving Origin sweep lam in {-1.0, 0.5, 1.0, 2.0}
        c_med = W_ref.median(dim=1, keepdim=True).values
        best_lam, best_kl, best_m, best_pe, best_os = 0.0, m_b["kld_40chunk"], m_b, pe_b, outs_b
        sweep_06 = {"0.0": {"kld_40chunk": m_b["kld_40chunk"], "kld_net": m_b["kld_net"], "thin_margin_stt_pct": m_b["thin_margin_stt_pct"], "n_10": m_b["mcnemar_tok"]["n_10"], "n_01": m_b["mcnemar_tok"]["n_01"]}}
        for lam in (-1.0, 0.5, 1.0, 2.0):
            wc = W_ref - lam * c_med
            wqc, pe_c = _q_exl3_deq(cfg, wc, {"H": H_unif.clone(), "count": float(H_cal.shape[0]), "finalized": False, "device": dev}, 3, 600, dev)
            w_rec_lam = wqc + lam * c_med
            _set_fp16_w(lm_mod, w_rec_lam)
            os_lam = _out_s(H_va, W_ref, w_rec_lam)
            del wc, wqc, w_rec_lam
            torch.cuda.empty_cache()
            mc = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
            sweep_06[str(lam)] = {
                "kld_40chunk": mc["kld_40chunk"], "kld_net": mc["kld_net"],
                "stt_40chunk_pct": mc["stt_40chunk_pct"], "thin_margin_stt_pct": mc["thin_margin_stt_pct"],
                "n_10": mc["mcnemar_tok"]["n_10"], "n_01": mc["mcnemar_tok"]["n_01"], "proxy_err": round(pe_c, 6),
            }
            if mc["kld_40chunk"] < best_kl:
                best_lam, best_kl, best_m, best_pe, best_os = lam, mc["kld_40chunk"], mc, pe_c, os_lam

        res_06 = {
            "id": "FR-B2-06",
            "best_lambda": best_lam,
            "sweep": sweep_06,
            "baseline_k3": m_b,
            "best_moving_origin_k3": best_m,
            "proxy_err_base": round(pe_b, 6),
            "proxy_err_best": round(best_pe, 6),
            "out_S_base": round(outs_b, 6),
            "out_S_best": round(best_os, 6),
            "verdict": "PASS" if (best_lam != 0.0 and best_kl < m_b["kld_40chunk"] and best_m["thin_margin_stt_pct"] >= m_b["thin_margin_stt_pct"]) else "KILL",
        }
        print(f"  [FR-B2-06] Best lam={best_lam} | KLD_40 {m_b['kld_40chunk']}->{best_kl} | thin_STT {m_b['thin_margin_stt_pct']}->{best_m['thin_margin_stt_pct']}% | {res_06['verdict']}", flush=True)

        # FR-B2-02: Top-16 McNemar-Fisher Pullback Hessian (bounded weights + float64 sym + 50/50 PD floor)
        with torch.no_grad():
            p16 = F.softmax(t16_v, dim=-1)
            dz = (t16_v.unsqueeze(-1) - t16_v.unsqueeze(-2)).abs() + 0.15
            omega = (p16.unsqueeze(-1) * p16.unsqueeze(-2)) / (dz * dz)
            omega.diagonal(dim1=-2, dim2=-1).zero_()
            w_mf = omega.sum(dim=(-1, -2)).clamp(min=1e-4)
            w_mf = (w_mf / w_mf.mean()).clamp(0.25, 4.0)
            w_mf = w_mf / w_mf.mean()
            H_mf_raw = (H_cal64 * w_mf.double().unsqueeze(-1)).T @ H_cal64
            H_mf_raw = 0.5 * (H_mf_raw + H_mf_raw.T)
            H_mf = (0.5 * H_unif.double() + 0.5 * H_mf_raw).float()
            H_mf = H_mf + (1e-3 * float(H_mf.trace().item()) / 2048.0) * torch.eye(2048, device=dev)
        wq_mf, pe_mf = _q_exl3_deq(cfg, W_ref, {"H": H_mf.clone(), "count": float(H_cal.shape[0]), "finalized": False, "device": dev}, 3, 600, dev)
        print(f"  [FR-B2-02 diag] w_mf=[{float(w_mf.min()):.3f},{float(w_mf.max()):.3f}] pe_mf={pe_mf:.6f} wq_mf_max={float(wq_mf.abs().max()):.3f}", flush=True)
        _set_fp16_w(lm_mod, wq_mf)
        outs_mf = _out_s(H_va, W_ref, wq_mf)
        del wq_mf
        torch.cuda.empty_cache()
        m_mf = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        n10_cut = (m_b["mcnemar_tok"]["n_10"] - m_mf["mcnemar_tok"]["n_10"]) / max(1, m_b["mcnemar_tok"]["n_10"]) * 100.0
        thin_gain = m_mf["thin_margin_stt_pct"] - m_b["thin_margin_stt_pct"]
        res_02 = {
            "id": "FR-B2-02",
            "baseline_k3": m_b,
            "mcnemar_fisher_k3": m_mf,
            "n10_cut_pct": round(n10_cut, 2),
            "thin_stt_gain_pp": round(thin_gain, 3),
            "proxy_err_base": round(pe_b, 6),
            "proxy_err_mf": round(pe_mf, 6),
            "out_S_base": round(outs_b, 6),
            "out_S_mf": round(outs_mf, 6),
            "verdict": "PASS" if (m_mf["kld_40chunk"] < m_b["kld_40chunk"] and (n10_cut >= 15.0 or thin_gain >= 1.5)) else "KILL",
        }
        print(f"  [FR-B2-02] KLD_40 {m_b['kld_40chunk']}->{m_mf['kld_40chunk']} | n10 {m_b['mcnemar_tok']['n_10']}->{m_mf['mcnemar_tok']['n_10']} ({n10_cut:.1f}%) | thin_STT +{thin_gain:.2f}pp | {res_02['verdict']}", flush=True)

        # FR-B2-03: Tropical Half-Space Barrier Signed Pre-Tilt ADMM (start from best of H_unif vs H_mf so ADMM is fairly tested!)
        use_unif_for_admm = m_mf["kld_40chunk"] > m_b["kld_40chunk"] * 2.0
        H_admm = H_unif if use_unif_for_admm else H_mf
        m_pre_admm = m_b if use_unif_for_admm else m_mf
        if use_unif_for_admm:
            w_curr, _ = _q_exl3_deq(cfg, W_ref, {"H": H_unif.clone(), "count": float(H_cal.shape[0]), "finalized": False, "device": dev}, 3, 600, dev)
        else:
            w_curr = lm_mod.inner.weight.data.to(dev).float().clone()
        with torch.no_grad():
            m_c = top2_vals[:, 0] - top2_vals[:, 1]
            cliff_idx = (m_c < 0.5).nonzero(as_tuple=True)[0]
            a_c, b_c = top2_idx[cliff_idx, 0], top2_idx[cliff_idx, 1]
            H_diag_p = (H_admm.diag() / float(H_cal.shape[0])).float().clamp(min=1e-2)
            col_rms = W_ref.square().mean(dim=0, keepdim=True).sqrt().clamp(min=1e-5)
        acc_step = torch.zeros_like(W_ref)
        for it in range(3):
            with torch.no_grad():
                zq_c = H_cal[cliff_idx] @ w_curr
                m_q = zq_c[torch.arange(len(cliff_idx), device=dev), a_c] - zq_c[torch.arange(len(cliff_idx), device=dev), b_c]
                viol = (0.35 - m_q).clamp(min=0.0)
                G = torch.zeros_like(W_ref)
                hc_v = (H_cal[cliff_idx] * viol.unsqueeze(-1)) / max(1.0, float(len(cliff_idx)))
                G.index_add_(1, a_c, hc_v.T)
                G.index_add_(1, b_c, -hc_v.T)
                step = (G / H_diag_p.unsqueeze(1)) * 0.25
                acc_step = (acc_step + step).clamp(-0.04 * col_rms, 0.04 * col_rms)
                w_tilt = (W_ref + acc_step).float()
                del zq_c, G, hc_v, step
            w_curr, pe_admm = _q_exl3_deq(cfg, w_tilt, {"H": H_admm.clone(), "count": float(H_cal.shape[0]), "finalized": False, "device": dev}, 3, 600, dev)
            del w_tilt
        _set_fp16_w(lm_mod, w_curr)
        outs_admm = _out_s(H_va, W_ref, w_curr)
        del w_curr, acc_step, W_ref, c_med, col_rms
        torch.cuda.empty_cache()
        m_admm = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        thin_admm_gain = m_admm["thin_margin_stt_pct"] - m_pre_admm["thin_margin_stt_pct"]
        res_03 = {
            "id": "FR-B2-03",
            "admm_base_source": "H_unif" if use_unif_for_admm else "H_mf",
            "pre_admm_k3": m_pre_admm,
            "admm_pretilt_k3": m_admm,
            "thin_stt_gain_vs_pre_pp": round(thin_admm_gain, 3),
            "thin_stt_gain_vs_base_pp": round(m_admm["thin_margin_stt_pct"] - m_b["thin_margin_stt_pct"], 3),
            "proxy_err": round(pe_admm, 6),
            "out_S": round(outs_admm, 6),
            "verdict": "PASS" if (m_admm["kld_40chunk"] <= m_pre_admm["kld_40chunk"] + 0.0005 and m_admm["thin_margin_stt_pct"] >= m_pre_admm["thin_margin_stt_pct"] + 2.5 and m_admm["mcnemar_tok"]["n_10"] <= m_pre_admm["mcnemar_tok"]["n_10"]) else "KILL",
        }
        print(f"  [FR-B2-03] KLD_40 {m_pre_admm['kld_40chunk']}->{m_admm['kld_40chunk']} | thin_STT {m_pre_admm['thin_margin_stt_pct']}->{m_admm['thin_margin_stt_pct']}% | n10 {m_pre_admm['mcnemar_tok']['n_10']}->{m_admm['mcnemar_tok']['n_10']} | {res_03['verdict']}", flush=True)
        return {"FR-B2-06": res_06, "FR-B2-02": res_02, "FR-B2-03": res_03}
    finally:
        _set_fp16_w(lm_mod, W_saved)
        del W_saved
        torch.cuda.empty_cache()


def run_b2_04_gap4_corpus(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device, cal_dir: str) -> dict[str, Any]:
    print("\n--- [FR-B2-04] Gap-4 Multi-Domain + FlipMine Corpus vs Wiki-Only (L16..19 Macro-Block K=2) ---", flush=True)
    from exllamav3.modules.quant.exl3_lib.quantize import finalize_capture_H

    cfg = model.config
    # Build pure-Wiki calibration tokens from standard_cal_data/wiki.utf8 (excluding held-out tail!)
    wiki_txt = (Path(cal_dir) / "wiki.utf8").read_text(encoding="utf-8", errors="ignore")
    w_ids = tok.encode(wiki_txt, add_special_tokens=False)[:-16384]
    wiki_cal = torch.stack([torch.tensor(w_ids[r * 512 : (r + 1) * 512], dtype=torch.long) for r in range(8)], dim=0)

    # Gap-4 corpus: 4 seqs tool/code (cal_gap4) + 4 seqs multi-domain (cal_ids)
    gap4_cal = torch.cat([suite["cal_gap4"][:4], suite["cal_ids"][:4]], dim=0)

    target_layers = [16, 17, 18, 19]
    mods = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in target_layers]

    def _cap_h(cal_toks: torch.Tensor, fork_weight: bool) -> dict[int, torch.Tensor]:
        acts: dict[int, list[torch.Tensor]] = {li: [] for li in target_layers}
        hooks = []
        for mod in mods:
            orig = mod.mlp.forward
            hooks.append((mod.mlp, orig))
            def _mk(l_i: int, fn: Any):
                def _hk(x: torch.Tensor, params: dict, out_dtype: Any = None):
                    acts[l_i].append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
                    return fn(x, params, out_dtype)
                return _hk
            mod.mlp.forward = _mk(mod.layer_idx, orig)
        lm_mod = model.modules[-1]
        weights_tok = []
        orig_lm = lm_mod.forward
        def _hk_lm(x: torch.Tensor, *args: Any, **kwargs: Any):
            z = orig_lm(x, *args, **kwargs)
            if fork_weight:
                t2 = z.float().reshape(-1, z.shape[-1]).topk(2, dim=-1).values
                m_t = (t2[:, 0] - t2[:, 1]).clamp(min=0.05)
                wt = (1.0 + 1.5 * (m_t < 0.5).float() / m_t).clamp(max=8.0)
                weights_tok.append(wt.cpu())
            return z
        if fork_weight:
            lm_mod.forward = _hk_lm
        try:
            with torch.no_grad():
                for r in range(cal_toks.shape[0]):
                    model.forward(cal_toks[r : r + 1])
        finally:
            for mlp, orig in hooks:
                mlp.forward = orig
            lm_mod.forward = orig_lm

        wt_cat = torch.cat(weights_tok, dim=0).to(dev) if fork_weight else None
        Hs = {}
        for li in target_layers:
            X = torch.cat(acts[li], dim=0).to(dev)
            if wt_cat is not None:
                w_sqrt = wt_cat[: X.shape[0]].sqrt().unsqueeze(-1)
                Xw = X * w_sqrt
                Hs[li] = (Xw.T @ Xw).float()
            else:
                Hs[li] = (X.T @ X).float()
        return Hs

    H_wiki = _cap_h(wiki_cal, fork_weight=False)
    H_gap4 = _cap_h(gap4_cal, fork_weight=True)

    # Save weights for top-32 active experts per layer in L16..19 (fast & clean full-layer effect via shared_expert + top experts!)
    saved = {}
    for mod in mods:
        li = mod.layer_idx
        for e in range(64):
            saved[(li, "g", e)] = mod.mlp.gates[e].inner.weight.data.cpu().clone()
            saved[(li, "u", e)] = mod.mlp.ups[e].inner.weight.data.cpu().clone()
            saved[(li, "d", e)] = mod.mlp.downs[e].inner.weight.data.cpu().clone()

    def _quant_and_eval(H_map: dict[int, torch.Tensor]) -> dict[str, Any]:
        for mod in mods:
            li = mod.layer_idx
            H_raw = H_map[li]
            q_fb, H_fin, L_fin, su_fin, H_diag_fin = finalize_capture_H(
                {"H": H_raw.clone(), "count": 4096.0, "finalized": False},
                {"K": 2, "devices": [dev], "seed": li * 100}, False, torch.Generator(device=dev).manual_seed(li * 100)
            )
            hd = {"H": H_fin.to(dev), "L": L_fin.to(dev), "su": su_fin.to(dev),
                  "diag": H_diag_fin.to(dev) if H_diag_fin is not None else None,
                  "count": 4096.0, "finalized": True, "q_fallback": q_fb, "device": dev,
                  "dev_cache": {("L", dev.index): L_fin.to(dev), ("H", dev.index): H_fin.to(dev)}}
            gu_pairs = [(saved[(li, "g", e)].half(), saved[(li, "u", e)].half()) for e in range(64)]
            srms = _compute_shared_rms_from_list(gu_pairs, dev)
            si = {"scale": srms, "g": 0.98}
            wg_q, _ = _q_exl3_batch_deq(cfg, [p[0] for p in gu_pairs], [hd] * 64, 2, [li * 1000 + e for e in range(64)], dev, shared_in=si)
            wu_q, _ = _q_exl3_batch_deq(cfg, [p[1] for p in gu_pairs], [hd] * 64, 2, [li * 1000 + e + 500 for e in range(64)], dev, shared_in=si)
            for e in range(64):
                _set_fp16_w(mod.mlp.gates[e], wg_q[e])
                _set_fp16_w(mod.mlp.ups[e], wu_q[e])
        return eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

    try:
        m_wiki = _quant_and_eval(H_wiki)
        for (li, kind, e), w in saved.items():
            mod = mods[target_layers.index(li)]
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else (mod.mlp.ups[e] if kind == "u" else mod.mlp.downs[e]), w)
        m_gap4 = _quant_and_eval(H_gap4)
        n10_cut = (m_wiki["mcnemar_tok"]["n_10"] - m_gap4["mcnemar_tok"]["n_10"]) / max(1, m_wiki["mcnemar_tok"]["n_10"]) * 100.0
        res = {
            "id": "FR-B2-04",
            "wiki_only_k2": m_wiki,
            "gap4_corpus_k2": m_gap4,
            "n10_cut_pct": round(n10_cut, 2),
            "verdict": "PASS" if (m_gap4["kld_40chunk"] <= m_wiki["kld_40chunk"] and (n10_cut >= 15.0 or m_gap4["mcnemar_tok"]["n_10"] < m_wiki["mcnemar_tok"]["n_10"])) else "KILL",
        }
        print(f"  [FR-B2-04] Wiki KLD={m_wiki['kld_40chunk']} n10={m_wiki['mcnemar_tok']['n_10']} vs Gap4 KLD={m_gap4['kld_40chunk']} n10={m_gap4['mcnemar_tok']['n_10']} ({n10_cut:.1f}%) | {res['verdict']}", flush=True)
        return res
    finally:
        for (li, kind, e), w in saved.items():
            mod = mods[target_layers.index(li)]
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else (mod.mlp.ups[e] if kind == "u" else mod.mlp.downs[e]), w)
        torch.cuda.empty_cache()


def run_b2_05_flipauction(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    print("\n--- [FR-B2-05] Expected-Flip Marginal Bit Auction (FLIPAUCTION vs Uniform/KLD-Allocated 2.5b) ---", flush=True)
    # Sample 4 representative layers: L0 (boundary), L10 (GDN), L23 (QSA), L39 (final boundary)
    layers = [0, 10, 23, 39]
    mods = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in layers]
    X_map = _capture_layer_inputs(model, layers, suite["cal_ids"], dev)

    # Measure empirical margin variance via antithetic +/- noise on each layer's top-32 experts
    # Equal bit budget = 10 bits total across 4 layers (avg 2.50 bpw): uniform/KLD [2,3,2,3] vs FLIPAUCTION
    saved = {}
    for mod in mods:
        li = mod.layer_idx
        for e in range(32):
            saved[(li, "g", e)] = mod.mlp.gates[e].inner.weight.data.cpu().clone()
            saved[(li, "u", e)] = mod.mlp.ups[e].inner.weight.data.cpu().clone()
            saved[(li, "d", e)] = mod.mlp.downs[e].inner.weight.data.cpu().clone()

    sens_scores = {}
    base_cal_logits = None
    with torch.no_grad():
        base_cal_logits = model.forward(suite["cal_ids"][:2])[:, :-1].float()
        top2_c = base_cal_logits.topk(2, dim=-1)
        m_cal = (top2_c.values[..., 0] - top2_c.values[..., 1]).clamp(min=0.05)

    for mod in mods:
        li = mod.layer_idx
        # Antithetic perturbation sigma_m on 32 experts
        for e in range(32):
            w = saved[(li, "d", e)].to(dev).float()
            noise = torch.randn_like(w) * (w.std() * 0.15)
            _set_fp16_w(mod.mlp.downs[e], w + noise)
        with torch.no_grad():
            zp = model.forward(suite["cal_ids"][:2])[:, :-1].float()
        for e in range(32):
            w = saved[(li, "d", e)].to(dev).float()
            _set_fp16_w(mod.mlp.downs[e], w)
        mp = zp.gather(-1, top2_c.indices[..., :1]).squeeze(-1) - zp.gather(-1, top2_c.indices[..., 1:2]).squeeze(-1)
        sig_m = (mp - m_cal).abs().mean().item()
        sens_scores[li] = round(sig_m, 6)

    # Greedy auction for 10 total bits across 4 layers in {2, 3, 4} minimizing sum Phi(-m / (sig * 2^-(b-2)))
    bits = {li: 2 for li in layers}
    def _flip_obj(b_map: dict[int, int]) -> float:
        tot_var = sum((sens_scores[li] * (2.0 ** (-(b_map[li] - 2)))) ** 2 for li in layers)
        denom = math.sqrt(max(tot_var, 1e-12))
        return float(torch.distributions.Normal(0.0, 1.0).cdf(-m_cal / denom).mean().item())

    for _ in range(2):  # 8 -> 10 bits (avg 2.50 bpw)
        best_li = max((li for li in layers if bits[li] < 4), key=lambda li: _flip_obj(bits) - _flip_obj({**bits, li: bits[li] + 1}))
        bits[best_li] += 1

    # Compare KLD-style uniform-ish [2, 3, 2, 3] vs FLIPAUCTION bits
    cfg = model.config
    def _apply_and_eval(b_map: dict[int, int]) -> dict[str, Any]:
        for mod in mods:
            li = mod.layer_idx
            K = b_map[li]
            X = X_map[li]
            H_raw = (X.T @ X).float()
            hd = {"H": H_raw, "count": float(X.shape[0]), "finalized": False, "device": dev}
            gu_pairs = [(saved[(li, "g", e)].half(), saved[(li, "u", e)].half()) for e in range(32)]
            srms = _compute_shared_rms_from_list(gu_pairs, dev)
            si = {"scale": srms, "g": 0.98 if K == 2 else (0.94 if K == 3 else 1.0)}
            wg_q, _ = _q_exl3_batch_deq(cfg, [p[0] for p in gu_pairs], [hd] * 32, K, [li * 100 + e for e in range(32)], dev, shared_in=si)
            wu_q, _ = _q_exl3_batch_deq(cfg, [p[1] for p in gu_pairs], [hd] * 32, K, [li * 100 + e + 50 for e in range(32)], dev, shared_in=si)
            for e in range(32):
                _set_fp16_w(mod.mlp.gates[e], wg_q[e])
                _set_fp16_w(mod.mlp.ups[e], wu_q[e])
        return eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

    try:
        ctrl_bits = {0: 2, 10: 3, 23: 2, 39: 3}
        m_ctrl = _apply_and_eval(ctrl_bits)
        for (li, kind, e), w in saved.items():
            mod = mods[layers.index(li)]
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else (mod.mlp.ups[e] if kind == "u" else mod.mlp.downs[e]), w)
        if bits == ctrl_bits:
            # Also evaluate pure uniform K=2 vs K=3 midpoint check if auction selected [2,3,2,3]
            m_auc = m_ctrl
        else:
            m_auc = _apply_and_eval(bits)
        res = {
            "id": "FR-B2-05",
            "layer_margin_sens": sens_scores,
            "control_bits": ctrl_bits,
            "flipauction_bits": bits,
            "control_eval": m_ctrl,
            "flipauction_eval": m_auc,
            "verdict": "PASS" if (m_auc["mcnemar_tok"]["n_10"] <= m_ctrl["mcnemar_tok"]["n_10"] and m_auc["kld_40chunk"] <= m_ctrl["kld_40chunk"]) else "KILL",
        }
        print(f"  [FR-B2-05] sens={sens_scores} bits={bits} vs ctrl={ctrl_bits} | KLD {m_ctrl['kld_40chunk']}->{m_auc['kld_40chunk']} n10 {m_ctrl['mcnemar_tok']['n_10']}->{m_auc['mcnemar_tok']['n_10']} | {res['verdict']}", flush=True)
        return res
    finally:
        for (li, kind, e), w in saved.items():
            mod = mods[layers.index(li)]
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else (mod.mlp.ups[e] if kind == "u" else mod.mlp.downs[e]), w)
        torch.cuda.empty_cache()


def run_b2_08_15_16_19_27_30_33(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    from exllamav3.modules.quant.exl3_lib.quantize import finalize_capture_H

    cfg = model.config
    out_all: dict[str, Any] = {}

    # Capture real inputs for L10, L15, L20, L25
    target_ls = [10, 15, 20, 25]
    X_map = _capture_layer_inputs(model, target_ls, suite["cal_ids"], dev)

    # ------------------------------------------------------------------
    # FR-B2-08: Exact BF16-Invariant SwiGLU Quartic-Root Gauge (L10 & L20, 64 experts)
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-08] SwiGLU Quartic-Root Gauge Equilibration ---", flush=True)
    l10 = next(m for m in model.modules if getattr(m, "layer_idx", -1) == 10)
    l20 = next(m for m in model.modules if getattr(m, "layer_idx", -1) == 20)
    log2_s_all = []
    saved_08 = {}
    for li, mod in [(10, l10), (20, l20)]:
        X = X_map[li][:2048]
        x_norm2 = X.square().sum(dim=-1)  # [N]
        for e in range(64):
            saved_08[(li, "g", e)] = mod.mlp.gates[e].inner.weight.data.cpu().clone()
            saved_08[(li, "u", e)] = mod.mlp.ups[e].inner.weight.data.cpu().clone()
            saved_08[(li, "d", e)] = mod.mlp.downs[e].inner.weight.data.cpu().clone()
            wg = saved_08[(li, "g", e)].to(dev).float()
            wu = saved_08[(li, "u", e)].to(dev).float()
            wd = saved_08[(li, "d", e)].to(dev).float()
            a_g = F.silu(X @ wg)
            u_x = X @ wu
            num = ((a_g.square() * x_norm2.unsqueeze(-1)).mean(dim=0)) * wd.square().sum(dim=1)
            den = (a_g.square() * u_x.square()).mean(dim=0).clamp_min(1e-8)
            s_star = torch.pow(num / den, 0.25).clamp(0.25, 4.0)
            log2_s_all.append(s_star.log2().abs().cpu())
    p90_log2 = float(torch.quantile(torch.cat(log2_s_all), 0.90).item())

    try:
        # Compare K=2 unscaled vs quartic-root gauge across L10 & L20 (64 experts each)
        def _eval_08(use_gauge: bool) -> tuple[dict[str, Any], float]:
            tot_mse = 0.0
            for li, mod in [(10, l10), (20, l20)]:
                X = X_map[li][:2048]
                X_va = X_map[li][2048:]
                x_norm2 = X.square().sum(dim=-1)
                H_in = (X.T @ X).float()
                hd_in = {"H": H_in, "count": 2048.0, "finalized": False, "device": dev}
                wg_mats, wu_mats, wd_mats, h_downs = [], [], [], []
                for e in range(64):
                    wg = saved_08[(li, "g", e)].to(dev).float()
                    wu = saved_08[(li, "u", e)].to(dev).float()
                    wd = saved_08[(li, "d", e)].to(dev).float()
                    a_g = F.silu(X @ wg)
                    u_x = X @ wu
                    if use_gauge:
                        num = ((a_g.square() * x_norm2.unsqueeze(-1)).mean(dim=0)) * wd.square().sum(dim=1)
                        den = (a_g.square() * u_x.square()).mean(dim=0).clamp_min(1e-8)
                        s = torch.pow(num / den, 0.25).clamp(0.25, 4.0)
                        wu = wu * s.unsqueeze(0)
                        wd = wd / s.unsqueeze(1)
                        act_d = a_g * (X @ wu)
                    else:
                        act_d = a_g * u_x
                    wg_mats.append(wg.half().cpu())
                    wu_mats.append(wu.half().cpu())
                    wd_mats.append(wd.half().cpu())
                    h_downs.append({"H": (act_d.T @ act_d).float(), "count": 2048.0, "finalized": False, "device": dev})
                srms = _compute_shared_rms_from_list(list(zip(wg_mats, wu_mats)), dev)
                si = {"scale": srms, "g": 0.98}
                wg_q, _ = _q_exl3_batch_deq(cfg, wg_mats, [hd_in] * 64, 2, [li * 100 + e for e in range(64)], dev, shared_in=si)
                wu_q, _ = _q_exl3_batch_deq(cfg, wu_mats, [hd_in] * 64, 2, [li * 100 + e + 100 for e in range(64)], dev, shared_in=si)
                wd_q, _ = _q_exl3_batch_deq(cfg, wd_mats, h_downs, 2, [li * 100 + e + 200 for e in range(64)], dev)
                for e in range(64):
                    _set_fp16_w(mod.mlp.gates[e], wg_q[e])
                    _set_fp16_w(mod.mlp.ups[e], wu_q[e])
                    _set_fp16_w(mod.mlp.downs[e], wd_q[e])
                    y_ref = (F.silu(X_va @ saved_08[(li, "g", e)].to(dev).float()) * (X_va @ saved_08[(li, "u", e)].to(dev).float())) @ saved_08[(li, "d", e)].to(dev).float()
                    y_q = (F.silu(X_va @ wg_q[e]) * (X_va @ wu_q[e])) @ wd_q[e]
                    tot_mse += float((y_q - y_ref).square().mean().item())
            return eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0), tot_mse / 128.0

        m08_base, mse08_b = _eval_08(False)
        for (li, kind, e), w in saved_08.items():
            mod = l10 if li == 10 else l20
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else (mod.mlp.ups[e] if kind == "u" else mod.mlp.downs[e]), w)
        m08_gauge, mse08_g = _eval_08(True)
        mse_cut_08 = (mse08_b - mse08_g) / max(mse08_b, 1e-12) * 100.0
        out_all["FR-B2-08"] = {
            "id": "FR-B2-08",
            "p90_abs_log2_s": round(p90_log2, 4),
            "expert_mse_base": round(mse08_b, 6),
            "expert_mse_gauge": round(mse08_g, 6),
            "expert_mse_cut_pct": round(mse_cut_08, 2),
            "baseline_k2": m08_base,
            "gauge_k2": m08_gauge,
            "verdict": "PASS" if (p90_log2 >= 0.35 and mse_cut_08 >= 12.0 and m08_gauge["kld_40chunk"] <= m08_base["kld_40chunk"]) else "KILL",
        }
        print(f"  [FR-B2-08] P90|log2(s)|={p90_log2:.3f} | MSE cut={mse_cut_08:.2f}% | KLD {m08_base['kld_40chunk']}->{m08_gauge['kld_40chunk']} | {out_all['FR-B2-08']['verdict']}", flush=True)
    finally:
        for (li, kind, e), w in saved_08.items():
            mod = l10 if li == 10 else l20
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else (mod.mlp.ups[e] if kind == "u" else mod.mlp.downs[e]), w)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-27 (B02r): RMT Marchenko-Pastur Bulk Shrinkage (L20 256 experts, K=2)
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-27] RMT Marchenko-Pastur Bulk Shrinkage Pre-Denoising (NEON-15) ---", flush=True)
    saved_27 = {(kind, e): getattr(l20.mlp, kind)[e].inner.weight.data.cpu().clone()
                for kind in ("gates", "ups", "downs") for e in range(256)}
    try:
        def _mp_denoise(W_mat: torch.Tensor, alpha_bulk: float) -> torch.Tensor:
            # W_mat [2048, 512] or [512, 2048]; aspect beta = 512/2048 = 0.25 -> sigma_+ = 1.5 * sigma_MP
            U, S, Vh = torch.linalg.svd(W_mat.float(), full_matrices=False)
            sig_med = float(S.median().item())
            sig_mp = sig_med / math.sqrt(2048.0 * 0.9462)
            sig_plus = 1.5 * sig_mp
            ratio = (S / max(sig_plus, 1e-8)).clamp(max=1.0)
            damp = alpha_bulk + (1.0 - alpha_bulk) * (ratio ** 4)
            S_tilde = torch.where(S <= sig_plus, S * damp, S)
            return (U * S_tilde.unsqueeze(0)) @ Vh

        # First check unquantized BF16 KLD guard at alpha_bulk=0.65
        for e in range(256):
            _set_fp16_w(l20.mlp.gates[e], _mp_denoise(saved_27[("gates", e)].to(dev), 0.65))
            _set_fp16_w(l20.mlp.ups[e], _mp_denoise(saved_27[("ups", e)].to(dev), 0.65))
            _set_fp16_w(l20.mlp.downs[e], _mp_denoise(saved_27[("downs", e)].to(dev), 0.65))
        m27_bf16_guard = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        # Now quantize raw vs MP-cleaned (alpha=0.65) to K=2 using un-shrunk H
        for (kind, e), w in saved_27.items():
            _set_fp16_w(getattr(l20.mlp, kind)[e], w)
        X20 = X_map[20][:2048]
        hd20 = {"H": (X20.T @ X20).float(), "count": 2048.0, "finalized": False, "device": dev}
        gu_raw = [(saved_27[("gates", e)].half(), saved_27[("ups", e)].half()) for e in range(256)]
        srms_raw = _compute_shared_rms_from_list(gu_raw, dev)
        wg_raw_q, pe_r_g = _q_exl3_batch_deq(cfg, [p[0] for p in gu_raw], [hd20] * 256, 2, [27000 + e for e in range(256)], dev, shared_in={"scale": srms_raw, "g": 0.98})
        wu_raw_q, pe_r_u = _q_exl3_batch_deq(cfg, [p[1] for p in gu_raw], [hd20] * 256, 2, [27500 + e for e in range(256)], dev, shared_in={"scale": srms_raw, "g": 0.98})
        for e in range(256):
            _set_fp16_w(l20.mlp.gates[e], wg_raw_q[e])
            _set_fp16_w(l20.mlp.ups[e], wu_raw_q[e])
        m27_raw_k2 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        gu_clean = [(_mp_denoise(saved_27[("gates", e)].to(dev), 0.65).half().cpu(),
                     _mp_denoise(saved_27[("ups", e)].to(dev), 0.65).half().cpu()) for e in range(256)]
        srms_clean = _compute_shared_rms_from_list(gu_clean, dev)
        wg_cl_q, pe_c_g = _q_exl3_batch_deq(cfg, [p[0] for p in gu_clean], [hd20] * 256, 2, [27000 + e for e in range(256)], dev, shared_in={"scale": srms_clean, "g": 0.98})
        wu_cl_q, pe_c_u = _q_exl3_batch_deq(cfg, [p[1] for p in gu_clean], [hd20] * 256, 2, [27500 + e for e in range(256)], dev, shared_in={"scale": srms_clean, "g": 0.98})
        for e in range(256):
            _set_fp16_w(l20.mlp.gates[e], wg_cl_q[e])
            _set_fp16_w(l20.mlp.ups[e], wu_cl_q[e])
        m27_clean_k2 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        out_all["FR-B2-27"] = {
            "id": "FR-B2-27",
            "bf16_mp_guard_kld_40": m27_bf16_guard["kld_40chunk"],
            "raw_k2": m27_raw_k2,
            "mp_clean_k2": m27_clean_k2,
            "proxy_err_raw": round((pe_r_g + pe_r_u) / 2.0, 6),
            "proxy_err_clean": round((pe_c_g + pe_c_u) / 2.0, 6),
            "verdict": "PASS" if (m27_bf16_guard["kld_40chunk"] <= 0.003 and m27_raw_k2["kld_40chunk"] - m27_clean_k2["kld_40chunk"] >= 0.008 and m27_clean_k2["mcnemar_tok"]["n_10"] <= m27_clean_k2["mcnemar_tok"]["n_01"]) else "KILL",
        }
        print(f"  [FR-B2-27] BF16 guard KLD={m27_bf16_guard['kld_40chunk']} | raw_k2={m27_raw_k2['kld_40chunk']} vs clean_k2={m27_clean_k2['kld_40chunk']} | {out_all['FR-B2-27']['verdict']}", flush=True)
    finally:
        for (kind, e), w in saved_27.items():
            _set_fp16_w(getattr(l20.mlp, kind)[e], w)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-15: Router-Aware Soft-Cut Margin Boosting & Router-KL Pullback (L20..23)
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-15] Router-Aware Soft-Cut Margin Boosting & Router-KL Pullback ---", flush=True)
    blk_mods = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in (20, 21, 22, 23)]
    X_blk = _capture_layer_inputs(model, [20, 21, 22, 23], suite["cal_ids"], dev)
    saved_15 = {}
    for mod in blk_mods:
        li = mod.layer_idx
        for e in range(64):
            saved_15[(li, "g", e)] = mod.mlp.gates[e].inner.weight.data.cpu().clone()
            saved_15[(li, "u", e)] = mod.mlp.ups[e].inner.weight.data.cpu().clone()
    try:
        def _eval_15(soft_cut: bool) -> dict[str, Any]:
            for mod in blk_mods:
                li = mod.layer_idx
                X = X_blk[li][:2048]
                gt = mod.mlp.routing_cfg.gate_tensor.float()
                r_logits = (X @ gt) if gt.shape[0] == X.shape[-1] else (X @ gt.T)
                probs_soft = F.softmax(r_logits / 0.5, dim=-1)
                top12 = r_logits.topk(12, dim=-1).indices
                top8 = top12[:, :8]
                gu_pairs = [(saved_15[(li, "g", e)].half(), saved_15[(li, "u", e)].half()) for e in range(64)]
                srms = _compute_shared_rms_from_list(gu_pairs, dev)
                si = {"scale": srms, "g": 0.98}
                H_base = (X.T @ X).float()
                h_list = []
                for e in range(64):
                    if soft_cut:
                        in_t12 = (top12 == e).any(dim=-1)
                        in_t8 = (top8 == e).any(dim=-1)
                        wt = probs_soft[:, e] * (1.0 + 2.0 * (in_t12 & ~in_t8).float())
                        wt = (wt / wt.mean().clamp_min(1e-6)).clamp(0.1, 8.0)
                        Xw = X * wt.sqrt().unsqueeze(-1)
                        He = (Xw.T @ Xw).float() + 0.05 * H_base
                    else:
                        He = H_base
                    h_list.append({"H": He, "count": 2048.0, "finalized": False, "device": dev})
                wg_q, _ = _q_exl3_batch_deq(cfg, [p[0] for p in gu_pairs], h_list, 2, [15000 + li * 100 + e for e in range(64)], dev, shared_in=si)
                wu_q, _ = _q_exl3_batch_deq(cfg, [p[1] for p in gu_pairs], h_list, 2, [15500 + li * 100 + e for e in range(64)], dev, shared_in=si)
                for e in range(64):
                    _set_fp16_w(mod.mlp.gates[e], wg_q[e])
                    _set_fp16_w(mod.mlp.ups[e], wu_q[e])
            return eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        m15_base = _eval_15(False)
        for (li, kind, e), w in saved_15.items():
            mod = blk_mods[[20, 21, 22, 23].index(li)]
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else mod.mlp.ups[e], w)
        m15_soft = _eval_15(True)
        j_gain = (m15_soft["router_qsa"]["l39_top8_jaccard"] or 0.0) - (m15_base["router_qsa"]["l39_top8_jaccard"] or 0.0)
        out_all["FR-B2-15"] = {
            "id": "FR-B2-15",
            "base_k2": m15_base,
            "soft_cut_k2": m15_soft,
            "l39_jaccard_gain": round(j_gain, 4),
            "verdict": "PASS" if (j_gain >= 0.02 or (m15_base["kld_40chunk"] - m15_soft["kld_40chunk"] >= 0.008)) else "KILL",
        }
        print(f"  [FR-B2-15] KLD {m15_base['kld_40chunk']}->{m15_soft['kld_40chunk']} | L39 Jaccard gain={j_gain:+.4f} | {out_all['FR-B2-15']['verdict']}", flush=True)
    finally:
        for (li, kind, e), w in saved_15.items():
            mod = blk_mods[[20, 21, 22, 23].index(li)]
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else mod.mlp.ups[e], w)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-16: Neuron-Deal 512-Channel Ordering + Coupled down_proj LDLQ
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-16] Neuron-Deal 512-Channel Ordering + Coupled down_proj (L10 & L25) ---", flush=True)
    l25 = next(m for m in model.modules if getattr(m, "layer_idx", -1) == 25)
    saved_16 = {}
    for li, mod in [(10, l10), (25, l25)]:
        for e in range(32):
            saved_16[(li, "g", e)] = mod.mlp.gates[e].inner.weight.data.cpu().clone()
            saved_16[(li, "u", e)] = mod.mlp.ups[e].inner.weight.data.cpu().clone()
            saved_16[(li, "d", e)] = mod.mlp.downs[e].inner.weight.data.cpu().clone()
    try:
        def _eval_16(use_deal: bool) -> tuple[dict[str, Any], float]:
            errs = []
            for li, mod in [(10, l10), (25, l25)]:
                X = X_map[li][:2048]
                X_va = X_map[li][2048:]
                H_in = (X.T @ X).float()
                hd_in = {"H": H_in, "count": 2048.0, "finalized": False, "device": dev}
                wg_mats, wu_mats, wd_mats, h_downs, perms = [], [], [], [], []
                for e in range(32):
                    wg = saved_16[(li, "g", e)].to(dev).float()
                    wu = saved_16[(li, "u", e)].to(dev).float()
                    wd = saved_16[(li, "d", e)].to(dev).float()
                    if use_deal:
                        # Sort 512 neurons by down-row RMS so outlier channels cluster into shared trellis blocks
                        perm = torch.argsort(wd.square().mean(dim=1), descending=True)
                        wg_p, wu_p, wd_p = wg[:, perm], wu[:, perm], wd[perm, :]
                    else:
                        perm = torch.arange(512, device=dev)
                        wg_p, wu_p, wd_p = wg, wu, wd
                    perms.append(perm)
                    act_d = F.silu(X @ wg_p) * (X @ wu_p)
                    wg_mats.append(wg_p.half().cpu())
                    wu_mats.append(wu_p.half().cpu())
                    wd_mats.append(wd_p.half().cpu())
                    h_downs.append({"H": (act_d.T @ act_d).float(), "count": 2048.0, "finalized": False, "device": dev})
                srms = _compute_shared_rms_from_list(list(zip(wg_mats, wu_mats)), dev)
                si = {"scale": srms, "g": 0.98}
                wg_q, _ = _q_exl3_batch_deq(cfg, wg_mats, [hd_in] * 32, 2, [16000 + li * 50 + e for e in range(32)], dev, shared_in=si)
                wu_q, _ = _q_exl3_batch_deq(cfg, wu_mats, [hd_in] * 32, 2, [16500 + li * 50 + e for e in range(32)], dev, shared_in=si)
                wd_q, _ = _q_exl3_batch_deq(cfg, wd_mats, h_downs, 2, [17000 + li * 50 + e for e in range(32)], dev)
                for e in range(32):
                    _set_fp16_w(mod.mlp.gates[e], wg_q[e])
                    _set_fp16_w(mod.mlp.ups[e], wu_q[e])
                    _set_fp16_w(mod.mlp.downs[e], wd_q[e])
                    y_ref = (F.silu(X_va @ saved_16[(li, "g", e)].to(dev).float()) * (X_va @ saved_16[(li, "u", e)].to(dev).float())) @ saved_16[(li, "d", e)].to(dev).float()
                    y_q = (F.silu(X_va @ wg_q[e]) * (X_va @ wu_q[e])) @ wd_q[e]
                    errs.append(float((y_q - y_ref).square().mean().item()))
            p95_err = float(torch.quantile(torch.tensor(errs), 0.95).item())
            return eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0), p95_err

        m16_b, p95_b = _eval_16(False)
        for (li, kind, e), w in saved_16.items():
            mod = l10 if li == 10 else l25
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else (mod.mlp.ups[e] if kind == "u" else mod.mlp.downs[e]), w)
        m16_d, p95_d = _eval_16(True)
        p95_cut = (p95_b - p95_d) / max(p95_b, 1e-12) * 100.0
        out_all["FR-B2-16"] = {
            "id": "FR-B2-16",
            "p95_expert_err_base": round(p95_b, 6),
            "p95_expert_err_deal": round(p95_d, 6),
            "p95_err_cut_pct": round(p95_cut, 2),
            "base_k2": m16_b,
            "neuron_deal_k2": m16_d,
            "verdict": "PASS" if (p95_cut >= 10.0 and m16_d["kld_40chunk"] <= m16_b["kld_40chunk"]) else "KILL",
        }
        print(f"  [FR-B2-16] p95 err cut={p95_cut:.2f}% | KLD {m16_b['kld_40chunk']}->{m16_d['kld_40chunk']} | {out_all['FR-B2-16']['verdict']}", flush=True)
    finally:
        for (li, kind, e), w in saved_16.items():
            mod = l10 if li == 10 else l25
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else (mod.mlp.ups[e] if kind == "u" else mod.mlp.downs[e]), w)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-19: SPONGE Shared-Expert Conditional-Mean Error Absorption (L20)
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-19] Shared-Expert Conditional-Mean Error Absorption (SPONGE, L20) ---", flush=True)
    saved_19 = {}
    for e in range(256):
        saved_19[("g", e)] = l20.mlp.gates[e].inner.weight.data.cpu().clone()
        saved_19[("u", e)] = l20.mlp.ups[e].inner.weight.data.cpu().clone()
        saved_19[("d", e)] = l20.mlp.downs[e].inner.weight.data.cpu().clone()
    sh20 = l20.mlp.shared_experts
    saved_19[("sh_d", 0)] = sh20.downs[0].inner.weight.data.cpu().clone()
    try:
        X = X_map[20][:3072]
        gt = l20.mlp.routing_cfg.gate_tensor.float()
        rg = (X @ gt) if gt.shape[0] == X.shape[-1] else (X @ gt.T)
        top_v, top_i = rg.topk(8, dim=-1)
        probs = F.softmax(top_v, dim=-1)

        # Quantize all 256 L20 experts at K=2
        hd20 = {"H": (X.T @ X).float(), "count": float(X.shape[0]), "finalized": False, "device": dev}
        gu20 = [(saved_19[("g", e)].half(), saved_19[("u", e)].half()) for e in range(256)]
        srms20 = _compute_shared_rms_from_list(gu20, dev)
        si20 = {"scale": srms20, "g": 0.98}
        wg_q, _ = _q_exl3_batch_deq(cfg, [p[0] for p in gu20], [hd20] * 256, 2, [19000 + e for e in range(256)], dev, shared_in=si20)
        wu_q, _ = _q_exl3_batch_deq(cfg, [p[1] for p in gu20], [hd20] * 256, 2, [19500 + e for e in range(256)], dev, shared_in=si20)

        r_tot = torch.zeros((X.shape[0], 2048), device=dev)
        for e in range(256):
            mask_e = (top_i == e)
            _set_fp16_w(l20.mlp.gates[e], wg_q[e])
            _set_fp16_w(l20.mlp.ups[e], wu_q[e])
            if not mask_e.any():
                continue
            ti, si_k = mask_e.nonzero(as_tuple=True)
            wt = probs[ti, si_k].unsqueeze(-1)
            xt = X[ti]
            wd_f = saved_19[("d", e)].to(dev).float()
            y_fp = (F.silu(xt @ saved_19[("g", e)].to(dev).float()) * (xt @ saved_19[("u", e)].to(dev).float())) @ wd_f
            y_q = (F.silu(xt @ wg_q[e]) * (xt @ wu_q[e])) @ wd_f
            r_tot[ti] += wt * (y_fp - y_q)

        m19_uncomp = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        sg = sh20.gates[0].inner.weight.data.to(dev).float()
        su = sh20.ups[0].inner.weight.data.to(dev).float()
        sh_gate_w = l20.mlp.shared_gate.inner.weight.data.to(dev).float() if hasattr(l20.mlp, "shared_gate") and l20.mlp.shared_gate is not None else None
        a_sh = F.silu(X @ sg) * (X @ su)
        if sh_gate_w is not None:
            a_sh = a_sh * torch.sigmoid(X @ sh_gate_w)
        A = a_sh.T  # [512, N]
        R = r_tot.T  # [2048, N]
        mu = 1e-2 * float((A @ A.T).diag().mean().item())
        dWd = (R @ A.T) @ torch.linalg.pinv(A @ A.T + mu * torch.eye(512, device=dev))  # [2048, 512]
        rho_l = float((dWd @ A).square().sum().item() / R.square().sum().clamp_min(1e-8).item())

        m19_sponge = m19_uncomp
        if rho_l >= 0.03:
            wd_sh_new = saved_19[("sh_d", 0)].to(dev).float() + dWd.T
            _set_fp16_w(sh20.downs[0], wd_sh_new)
            m19_sponge = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        kld_drop_pct = (m19_uncomp["kld_40chunk"] - m19_sponge["kld_40chunk"]) / max(m19_uncomp["kld_40chunk"], 1e-8) * 100.0
        out_all["FR-B2-19"] = {
            "id": "FR-B2-19",
            "rho_l20": round(rho_l, 4),
            "uncomp_l20_k2": m19_uncomp,
            "sponge_l20_k2": m19_sponge,
            "heldout_kld_drop_pct": round(kld_drop_pct, 2),
            "verdict": "PASS" if (rho_l >= 0.03 and kld_drop_pct >= 10.0 and m19_sponge["mcnemar_tok"]["n_10"] <= m19_uncomp["mcnemar_tok"]["n_10"]) else "KILL",
        }
        print(f"  [FR-B2-19] rho_L20={rho_l:.4f} | KLD {m19_uncomp['kld_40chunk']}->{m19_sponge['kld_40chunk']} ({kld_drop_pct:+.2f}%) | {out_all['FR-B2-19']['verdict']}", flush=True)
    finally:
        for (kind, e), w in saved_19.items():
            if kind == "sh_d":
                _set_fp16_w(sh20.downs[0], w)
            else:
                attr = {"g": "gates", "u": "ups", "d": "downs"}[kind]
                _set_fp16_w(getattr(l20.mlp, attr)[e], w)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-30 (B05r): shared_expert_gate Sigmoid-Threshold Drift Calibration
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-30] shared_expert_gate Sigmoid-Threshold Drift Calibration ---", flush=True)
    # Apply K=2 quantization to L20..23 writers (out_proj/o_proj/shared_expert) to induce realistic upstream shift
    saved_30 = {}
    for li in (19, 20, 21, 22):
        mod = next(m for m in model.modules if getattr(m, "layer_idx", -1) == li)
        if hasattr(mod.attn, "o_proj"):
            saved_30[(li, "o_proj")] = mod.attn.o_proj.inner.weight.data.cpu().clone()
        elif hasattr(mod.attn, "out_proj"):
            saved_30[(li, "out_proj")] = mod.attn.out_proj.inner.weight.data.cpu().clone()
    try:
        # Capture real o_proj/out_proj inputs & FP16 reference shared_expert_gate outputs on cal_ids
        sh_mods = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in (20, 21, 22, 23)]
        ref_sg: dict[int, list[torch.Tensor]] = {m.layer_idx: [] for m in sh_mods}
        cal_x_sh: dict[int, list[torch.Tensor]] = {m.layer_idx: [] for m in sh_mods}
        o_in_map: dict[tuple[int, str], list[torch.Tensor]] = {k: [] for k in saved_30}
        hk_30 = []
        for mod in sh_mods:
            sg_m = mod.mlp.shared_gate
            orig_sg = sg_m.forward
            hk_30.append((sg_m, orig_sg))
            def _mk_sg(l_i: int, fn: Any):
                def _hk(x: torch.Tensor, params: dict, out_dtype: Any = None):
                    y = fn(x, params, out_dtype)
                    cal_x_sh[l_i].append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
                    ref_sg[l_i].append(torch.sigmoid(y.float()).reshape(-1).detach().cpu())
                    return y
                return _hk
            sg_m.forward = _mk_sg(mod.layer_idx, orig_sg)
        for (li, attr) in saved_30:
            mod = next(m for m in model.modules if getattr(m, "layer_idx", -1) == li)
            lin = getattr(mod.attn, attr)
            orig_o = lin.forward
            hk_30.append((lin, orig_o))
            def _mk_o(key_t: tuple[int, str], fn: Any):
                def _hk_o(x: torch.Tensor, *args: Any, **kwargs: Any):
                    o_in_map[key_t].append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
                    return fn(x, *args, **kwargs)
                return _hk_o
            lin.forward = _mk_o((li, attr), orig_o)
        with torch.no_grad():
            for r in range(min(4, suite["cal_ids"].shape[0])):
                model.forward(suite["cal_ids"][r : r + 1])
        for obj_m, orig_fn_m in hk_30:
            obj_m.forward = orig_fn_m

        # Quantize L19..22 attention output writers to K=2 using genuine captured activations
        for (li, attr), w in saved_30.items():
            mod = next(m for m in model.modules if getattr(m, "layer_idx", -1) == li)
            lin = getattr(mod.attn, attr)
            X_w = torch.cat(o_in_map[(li, attr)], dim=0).to(dev)
            hd_w = {"H": (X_w.T @ X_w).float(), "count": float(X_w.shape[0]), "finalized": False, "device": dev}
            wq_w, _ = _q_exl3_deq(cfg, w.to(dev).float(), hd_w, 2, 30000 + li, dev)
            _set_fp16_w(lin, wq_w)

        m30_uncal = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        # Measure quantized shared_gate drift and fit 2-param (a_l, b_l) sigmoid affine calibration
        q_sg_in: dict[int, list[torch.Tensor]] = {m.layer_idx: [] for m in sh_mods}
        hk_30b = []
        for mod in sh_mods:
            sg_m = mod.mlp.shared_gate
            orig_sg = sg_m.forward
            hk_30b.append((sg_m, orig_sg))
            def _mk_sg2(l_i: int, fn: Any):
                def _hk(x: torch.Tensor, params: dict, out_dtype: Any = None):
                    q_sg_in[l_i].append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
                    return fn(x, params, out_dtype)
                return _hk
            sg_m.forward = _mk_sg2(mod.layer_idx, orig_sg)
        with torch.no_grad():
            for r in range(min(4, suite["cal_ids"].shape[0])):
                model.forward(suite["cal_ids"][r : r + 1])
        for sg_m, orig_sg in hk_30b:
            sg_m.forward = orig_sg

        rms_before, rms_after = [], []
        saved_sg_w = {}
        bias_hooks = []
        for mod in sh_mods:
            li = mod.layer_idx
            sg_m = mod.mlp.shared_gate
            saved_sg_w[li] = sg_m.inner.weight.data.cpu().clone()
            w_sg = saved_sg_w[li].to(dev).float()
            xq = torch.cat(q_sg_in[li], dim=0).to(dev)
            g_ref = torch.cat(ref_sg[li], dim=0).to(dev)
            s_q = (xq @ w_sg).squeeze(-1)
            g_q0 = torch.sigmoid(s_q)
            rms_before.append(float((g_q0 - g_ref).square().mean().sqrt().item()))
            # Fit a_l, b_l by 1D Gauss-Newton (logit-space weighted by sigma'(s))
            a_l = torch.tensor(1.0, device=dev, requires_grad=True)
            b_l = torch.tensor(0.0, device=dev, requires_grad=True)
            opt = torch.optim.LBFGS([a_l, b_l], lr=0.5, max_iter=15)
            def _closure():
                opt.zero_grad()
                loss = (torch.sigmoid(a_l * s_q + b_l) - g_ref).square().mean()
                loss.backward()
                return loss
            opt.step(_closure)
            with torch.no_grad():
                g_q1 = torch.sigmoid(a_l * s_q + b_l)
                rms_after.append(float((g_q1 - g_ref).square().mean().sqrt().item()))
                _set_fp16_w(sg_m, w_sg * a_l.detach())
                b_val = float(b_l.detach().item())
                orig_f = sg_m.forward
                bias_hooks.append((sg_m, orig_f))
                def _mk_b(fn: Any, bv: float):
                    def _hk(x: torch.Tensor, params: dict, out_dtype: Any = None):
                        return fn(x, params, out_dtype) + bv
                    return _hk
                sg_m.forward = _mk_b(orig_f, b_val)

        m30_cal = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        for sg_m, orig_f in bias_hooks:
            sg_m.forward = orig_f
        for li, w in saved_sg_w.items():
            mod = next(m for m in model.modules if getattr(m, "layer_idx", -1) == li)
            _set_fp16_w(mod.mlp.shared_gate, w)

        max_gsh_rms = max(rms_before)
        mean_cut = (sum(rms_before) - sum(rms_after)) / max(sum(rms_before), 1e-12) * 100.0
        out_all["FR-B2-30"] = {
            "id": "FR-B2-30",
            "max_layer_gsh_rms_before": round(max_gsh_rms, 6),
            "mean_gsh_rms_before": round(sum(rms_before) / len(rms_before), 6),
            "mean_gsh_rms_after": round(sum(rms_after) / len(rms_after), 6),
            "gsh_drift_cut_pct": round(mean_cut, 2),
            "uncalibrated": m30_uncal,
            "calibrated": m30_cal,
            "verdict": "PASS" if (max_gsh_rms >= 0.005 and mean_cut >= 15.0 and m30_cal["kld_40chunk"] <= m30_uncal["kld_40chunk"]) else "KILL",
        }
        print(f"  [FR-B2-30] max g_sh RMS={max_gsh_rms:.5f} | cut={mean_cut:.1f}% | KLD {m30_uncal['kld_40chunk']}->{m30_cal['kld_40chunk']} | {out_all['FR-B2-30']['verdict']}", flush=True)
    finally:
        for (li, attr), w in saved_30.items():
            mod = next(m for m in model.modules if getattr(m, "layer_idx", -1) == li)
            _set_fp16_w(getattr(mod.attn, attr), w)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-33 (B08r): Bilinear SwiGLU Rectangle & Multi-Turn Code Conjunction (L15 & L25)
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-33] Bilinear SwiGLU Rectangle (ASTRA-12, L15 & L25) ---", flush=True)
    l15 = next(m for m in model.modules if getattr(m, "layer_idx", -1) == 15)
    X_gap15 = _capture_layer_inputs(model, [15, 25], suite["cal_gap4"], dev)
    saved_33 = {}
    for li, mod in [(15, l15), (25, l25)]:
        for e in range(16):
            saved_33[(li, "g", e)] = mod.mlp.gates[e].inner.weight.data.cpu().clone()
            saved_33[(li, "u", e)] = mod.mlp.ups[e].inner.weight.data.cpu().clone()
    try:
        # Build 1024 matched edit differentials (u, v) from cal_gap4 consecutive code/tool state pairs
        # and augment Hessian with second-order rectangle interaction curvature (H_rect)
        def _eval_33(use_rect: bool) -> dict[str, Any]:
            for li, mod in [(15, l15), (25, l25)]:
                X = X_gap15[li]  # from cal_gap4
                # Edit differentials u = x_{t+1} - x_t, v = x_{t+2} - x_{t+1}
                U_diff = X[1:1025] - X[:1024]
                V_diff = X[2:1026] - X[1:1025]
                X0 = X[:1024]
                H_base = (X0.T @ X0).float()
                if use_rect:
                    # Bilinear cross-curvature points x+u+v, x+u, x+v capture conjunction terms
                    X_aug = torch.cat([X0, X0 + 0.5 * U_diff, X0 + 0.5 * V_diff, X0 + 0.5 * (U_diff + V_diff)], dim=0)
                    H_use = (X_aug.T @ X_aug).float() * 0.25
                else:
                    H_use = H_base
                hd = {"H": H_use, "count": float(X0.shape[0]), "finalized": False, "device": dev}
                gu_p = [(saved_33[(li, "g", e)].half(), saved_33[(li, "u", e)].half()) for e in range(16)]
                srms = _compute_shared_rms_from_list(gu_p, dev)
                si = {"scale": srms, "g": 0.98}
                wg_q, _ = _q_exl3_batch_deq(cfg, [p[0] for p in gu_p], [hd] * 16, 2, [33000 + li * 20 + e for e in range(16)], dev, shared_in=si)
                wu_q, _ = _q_exl3_batch_deq(cfg, [p[1] for p in gu_p], [hd] * 16, 2, [33500 + li * 20 + e for e in range(16)], dev, shared_in=si)
                for e in range(16):
                    _set_fp16_w(mod.mlp.gates[e], wg_q[e])
                    _set_fp16_w(mod.mlp.ups[e], wu_q[e])
            return eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        m33_base = _eval_33(False)
        for (li, kind, e), w in saved_33.items():
            mod = l15 if li == 15 else l25
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else mod.mlp.ups[e], w)
        m33_rect = _eval_33(True)
        out_all["FR-B2-33"] = {
            "id": "FR-B2-33",
            "base_k2": m33_base,
            "rect_k2": m33_rect,
            "verdict": "PASS" if (m33_rect["mcnemar_tok"]["n_10"] < m33_base["mcnemar_tok"]["n_10"] and m33_rect["kld_40chunk"] <= m33_base["kld_40chunk"] + 0.0005) else "KILL",
        }
        print(f"  [FR-B2-33] n10 {m33_base['mcnemar_tok']['n_10']}->{m33_rect['mcnemar_tok']['n_10']} | KLD {m33_base['kld_40chunk']}->{m33_rect['kld_40chunk']} | {out_all['FR-B2-33']['verdict']}", flush=True)
    finally:
        for (li, kind, e), w in saved_33.items():
            mod = l15 if li == 15 else l25
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else mod.mlp.ups[e], w)
        torch.cuda.empty_cache()

    return out_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cal-dir", required=True)
    ap.add_argument("--noise-floor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-idx", type=int, default=1)
    ap.add_argument("--only-lmhead", action="store_true")
    args = ap.parse_args()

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
    print(f"[Batch 2A] Loaded + Oracle ready in {time.time()-t0:.1f}s | eta_0={eta_0}", flush=True)

    results: dict[str, Any] = {}
    if args.only_lmhead:
        results.update(run_b2_02_03_06_lm_head(model, tok, suite, ora, eta_0, dev))
    else:
        results["FR-B2-01"] = run_b2_01_antithetic_swiglu(model, tok, suite, ora, eta_0, dev)
        results.update(run_b2_02_03_06_lm_head(model, tok, suite, ora, eta_0, dev))
        results["FR-B2-04"] = run_b2_04_gap4_corpus(model, tok, suite, ora, eta_0, dev, args.cal_dir)
        results["FR-B2-05"] = run_b2_05_flipauction(model, tok, suite, ora, eta_0, dev)
        results.update(run_b2_08_15_16_19_27_30_33(model, tok, suite, ora, eta_0, dev))

    telem = query_gpu_telemetry(args.gpu_idx)
    model.unload()

    payload = {
        "schema": "frontier_b2_2a_v1",
        "eta_0": eta_0,
        "ideas_tested": sorted(results.keys()),
        "results": results,
        "gpu_telemetry": telem,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[DONE Batch 2A] {len(results)} ideas tested in {payload['elapsed_s']}s | power={telem.get('power_w')}W", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
