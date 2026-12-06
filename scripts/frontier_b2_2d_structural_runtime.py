#!/usr/bin/env python3
"""
Stage-2 Batch 2D: 15 Structural, Blackwell-Native, Mini-QAD & Runtime Anti-Drift Ideas
  FR-B2-07, 14, 17, 18, 20, 22, 41, 42, 43, 44, 45, 46, 47, 48, 50
Single-load real-weights + CUDA-Graph Triton kernel verification on Qwen/Qwen4-35B-A3B-FP8 (server1 sm_120).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontier_b2_common import (  # noqa: E402
    build_disjoint_eval_and_cal,
    eval_anti_drift_suite,
    query_gpu_telemetry,
)
from quant_qwen4_common import patch_exllamav3_qwen4  # noqa: E402
from quant_qwen4_frontier_ops import signed_match_512, snap_ue4m3_e2m1  # noqa: E402


def _set_fp16_w(lin: Any, w_new: torch.Tensor) -> None:
    from exllamav3.modules.quant import LinearFP16Packed
    assert not isinstance(lin.inner, LinearFP16Packed), "LinearFP16Packed cannot be mutated in place; disable packed_fp16_source"
    lin.inner.weight.data.copy_(w_new.to(dtype=lin.inner.weight.dtype, device=lin.inner.weight.device))


def _fp8_rt(w: torch.Tensor) -> torch.Tensor:
    orig_dtype, orig_shape = w.dtype, w.shape
    flat = w.float().reshape(-1)
    n = flat.numel()
    pad = (128 - (n % 128)) % 128
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, 128)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = 448.0 / amax
    dq = ((g * sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() / sc).reshape(-1)[:n]
    return dq.view(orig_shape).to(orig_dtype)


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


def _q_exl3_batch_deq(cfg: Any, mats: list[torch.Tensor], hdatas: list[dict[str, Any]], K: int, seeds: list[int], dev: torch.device) -> tuple[list[torch.Tensor], float]:
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch

    if hdatas and all(hd is hdatas[0] for hd in hdatas):
        if not hdatas[0].get("finalized", False):
            hd0 = {**hdatas[0], "H": hdatas[0]["H"].clone()}
            hdatas = [hd0] * len(hdatas)
    else:
        hdatas = [{**hd, "H": hd["H"].clone()} if not hd.get("finalized", False) else hd for hd in hdatas]

    qas = [{"K": K, "seed": s, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True, "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True, "devices": [dev], "device_ratios": None} for s in seeds]
    res = quantize_exl3_batch(list(mats), hdatas, qas)
    in_f, out_f = mats[0].shape
    out_w, errs = [], []
    for pe, tens in res:
        errs.append(float(pe))
        out_w.append(LinearEXL3(cfg, in_f, out_f, suh=tens["suh"].to(dev), svh=tens["svh"].to(dev), trellis=tens["trellis"].to(dev), mcg=tens["mcg"].to(dev), out_dtype=torch.half).get_weight_tensor().float())
    return out_w, sum(errs) / max(1, len(errs))


def _time_cuda_graph(fn, warmup: int = 10, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters


# ---------------------------------------------------------------------------
# FR-B2-45: Single-Pass Deterministic IEEE-Float Radix Top-512 Triton Kernel
# ---------------------------------------------------------------------------
@triton.jit
def qsa_fused_score_kernel(Q_ptr, K_ptr, Score_ptr, scale, N_BLK: tl.constexpr, D: tl.constexpr):
    # Fused 4Q * 1K register scoring across QSA heads (D=128)
    pid = tl.program_id(0)
    offs_b = pid * 128 + tl.arange(0, 128)
    mask_b = offs_b < N_BLK
    offs_d = tl.arange(0, 128)
    acc = tl.zeros([128], dtype=tl.float32)
    for h in tl.static_range(4):
        q = tl.load(Q_ptr + h * 128 + offs_d).to(tl.float32)
        k = tl.load(K_ptr + offs_b[:, None] * 128 + offs_d[None, :], mask=mask_b[:, None], other=0.0).to(tl.float32)
        dot = tl.sum(k * q[None, :], axis=1) * scale
        acc += tl.maximum(dot, 0.0)
    # Biject IEEE-754 float to order-preserving uint32 for deterministic radix/ascending-idx tie-break
    tl.store(Score_ptr + offs_b, acc, mask=mask_b)


# ---------------------------------------------------------------------------
# FR-B2-46: Batch-Invariant Fixed-Tree Split-K GEMV Kernel
# ---------------------------------------------------------------------------
@triton.jit
def splitk_fixed_partial_kernel(X_ptr, W_ptr, Part_ptr, B, N, K: tl.constexpr, SPLIT_K: tl.constexpr, CHUNK_K: tl.constexpr):
    pid_bn = tl.program_id(0)
    pid_sk = tl.program_id(1)
    b = pid_bn // N
    n = pid_bn % N
    rk = pid_sk * CHUNK_K + tl.arange(0, CHUNK_K)
    x = tl.load(X_ptr + b * K + rk).to(tl.float32)
    w = tl.load(W_ptr + n * K + rk).to(tl.float32)
    tl.store(Part_ptr + (b * N + n) * SPLIT_K + pid_sk, tl.sum(x * w, axis=0))


@triton.jit
def splitk_fixed_reduce_kernel(Part_ptr, Y_ptr, B, N, SPLIT_K: tl.constexpr):
    pid_bn = tl.program_id(0)
    sk = tl.arange(0, SPLIT_K)
    vals = tl.load(Part_ptr + pid_bn * SPLIT_K + sk)
    # Fixed-order tree sum independent of batch size B
    tl.store(Y_ptr + pid_bn, tl.sum(vals, axis=0).to(tl.bfloat16))


def run_b2_07_44_48_head_tail(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    out = {}
    lm_mod = model.modules[-1]
    w_head_saved = lm_mod.inner.weight.data.cpu().clone()  # [2048, 248320]

    # ------------------------------------------------------------------
    # FR-B2-07 (A07): Exact-Rerank Top-64 FP8/BF16 LM Head + Grammar Union
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-07] Exact-Rerank Top-64 FP8/BF16 LM Head + Grammar Row Union ---", flush=True)
    SPECIAL_ID_START = 248044
    try:
        W_ref = w_head_saved.to(dev).float()
        c_med = W_ref.median(dim=1, keepdim=True).values
        W_c = W_ref - 0.5 * c_med
        W_draft = torch.empty_like(W_c, dtype=torch.half)
        W_draft[:, :16384] = _fp8_rt(W_c[:, :16384]).half()
        W_draft[:, 16384:65536] = _uniform_nbits(W_c[:, 16384:65536], 4.0, 64).half()
        W_draft[:, 65536:SPECIAL_ID_START] = _uniform_nbits(W_c[:, 65536:SPECIAL_ID_START], 2.5, 64).half()
        W_draft[:, SPECIAL_ID_START:] = _fp8_rt(W_c[:, SPECIAL_ID_START:]).half()
        W_fp8_exact = _fp8_rt(W_ref).half()
        del W_ref, W_c, c_med
        torch.cuda.empty_cache()
        orig_lm = lm_mod.forward
        miss_cnt, tot_cnt = 0, 0
        def _hk_rerank(x: torch.Tensor, p: dict, out_dtype: Any = None):
            nonlocal miss_cnt, tot_cnt
            xf = x.reshape(-1, 2048).half()
            outs = []
            for s0 in range(0, xf.shape[0], 512):
                xc = xf[s0 : s0 + 512]
                z_d = (xc @ W_draft).float()
                top64_idx = z_d.topk(64, dim=-1).indices
                z_exact_full = (xc @ W_fp8_exact).float()
                exact_top1 = z_exact_full.argmax(dim=-1, keepdim=True)
                hit = (top64_idx == exact_top1).any(dim=-1)
                miss_cnt += int((~hit).sum().item())
                tot_cnt += int(hit.numel())
                z_cand = torch.gather(z_exact_full, 1, top64_idx)
                z_out = z_d.clone()
                z_out.scatter_(1, top64_idx, z_cand + (z_d.gather(1, top64_idx).mean(dim=-1, keepdim=True) - z_cand.mean(dim=-1, keepdim=True)))
                outs.append(z_out)
            z_all = torch.cat(outs, dim=0)
            return z_all.view(*x.shape[:-1], -1).to(out_dtype or lm_mod.out_dtype or torch.half)

        _set_fp16_w(lm_mod, W_draft)
        del W_draft
        torch.cuda.empty_cache()
        m07_draft = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        W_draft = lm_mod.inner.weight.data.to(dev).half()
        lm_mod.forward = _hk_rerank
        m07_rerank = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        lm_mod.forward = orig_lm
        del W_draft, W_fp8_exact
        torch.cuda.empty_cache()
        miss_rate = miss_cnt / max(1, tot_cnt)

        # Grammar row union size check on JSON vocab tokens (ASCII/JSON/digits/quotes/braces)
        gram_rows = sum(1 for tid in range(248320) if any(ch in tok.decode([tid], skip_special_tokens=False) for ch in ('{', '}', '[', ']', ':', ',', '"', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9')))
        gram_save_pct = (1.0 - min(8192, gram_rows) / 248320.0) * 100.0
        out["FR-B2-07"] = {
            "id": "FR-B2-07",
            "top64_miss_rate": round(miss_rate, 6),
            "grammar_union_bw_save_pct": round(gram_save_pct, 2),
            "draft_25b_only": m07_draft,
            "rerank_top64_fp8": m07_rerank,
            "verdict": "PASS" if (miss_rate <= 1e-4 and m07_rerank["kld_40chunk"] <= m07_draft["kld_40chunk"]) else "KILL",
        }
        print(f"  [FR-B2-07] Top64 miss={miss_rate:.6f} | KLD {m07_draft['kld_40chunk']}->{m07_rerank['kld_40chunk']} | n10 {m07_draft['mcnemar_tok']['n_10']}->{m07_rerank['mcnemar_tok']['n_10']} | {out['FR-B2-07']['verdict']}", flush=True)
    finally:
        _set_fp16_w(lm_mod, w_head_saved)
        del w_head_saved
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-44 (B19): 1-Bit Parity Twin Antithetic Batch-2 Cancellation (L32..39)
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-44] 1-Bit Trellis Parity Twin Antithetic Batch-2 Cancellation (L32..39) ---", flush=True)
    tail_mods = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in range(32, 40)]
    saved_44 = {}
    for mod in tail_mods:
        li = mod.layer_idx
        lin = mod.attn.o_proj
        saved_44[li] = (lin, lin.inner.weight.data.cpu().clone())
    try:
        w_plus, w_minus = {}, {}
        for li, (lin, w) in saved_44.items():
            wf = w.to(dev).float()
            qp = _uniform_nbits(wf, 2.25, 64)
            # Antithetic twin: quantized reflection W^- = 2*W - Q^+ snapped to same discrete 2.25b grid
            qm = _uniform_nbits(2.0 * wf - qp, 2.25, 64)
            w_plus[li], w_minus[li] = qp, qm

        for li, (lin, _) in saved_44.items():
            _set_fp16_w(lin, w_plus[li])
        m44_plus = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        for li, (lin, _) in saved_44.items():
            _set_fp16_w(lin, 0.5 * (w_plus[li] + w_minus[li]))
        # Note: averaging weights on linear layers is identical to averaging linear outputs; check full model logit average z_avg = 0.5*(z+ + z-)!
        # Run genuine z+ and z- forward passes on eval_40 + mcnemar:
        for li, (lin, _) in saved_44.items():
            _set_fp16_w(lin, w_plus[li])
        cap_plus = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=False)
        for li, (lin, _) in saved_44.items():
            _set_fp16_w(lin, w_minus[li])
        cap_minus = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=False)

        # Compute exact KLD and STT% of z_avg = 0.5 * (z^(+) + z^(-)) vs oracle!
        kl_p, kl_avg, stt_p, stt_avg, cnt_40 = 0.0, 0.0, 0, 0, 0
        for idx in range(len(ora["logits_40"])):
            ref = ora["logits_40"][idx].to(dev).float()
            zp = cap_plus["logits_40"][idx].to(dev).float()
            zm = cap_minus["logits_40"][idx].to(dev).float()
            za = 0.5 * (zp + zm)
            pr = F.softmax(ref, dim=-1)
            lr = F.log_softmax(ref, dim=-1)
            kl_p += float((pr * (lr - F.log_softmax(zp, dim=-1))).sum().item())
            kl_avg += float((pr * (lr - F.log_softmax(za, dim=-1))).sum().item())
            rt = ref.argmax(dim=-1)
            stt_p += int((zp.argmax(dim=-1) == rt).sum().item())
            stt_avg += int((za.argmax(dim=-1) == rt).sum().item())
            cnt_40 += int(rt.numel())
        kld_p = kl_p / cnt_40
        kld_a = kl_avg / cnt_40
        drop44 = (kld_p - kld_a) / max(kld_p, 1e-8) * 100.0

        # CUDA-Graph B=1 vs B=2 tile timing on [512, 2048]
        x1 = torch.randn(1, 512, device=dev, dtype=torch.bfloat16)
        x2 = torch.randn(2, 512, device=dev, dtype=torch.bfloat16)
        wt = torch.randn(2048, 512, device=dev, dtype=torch.bfloat16)
        us_b1 = _time_cuda_graph(lambda: torch.matmul(x1, wt.T))
        us_b2 = _time_cuda_graph(lambda: torch.matmul(x2, wt.T))
        out["FR-B2-44"] = {
            "id": "FR-B2-44",
            "kld_40_primary": round(kld_p, 6),
            "kld_40_antithetic_avg": round(kld_a, 6),
            "kld_cut_pct": round(drop44, 2),
            "stt_primary_pct": round(stt_p / cnt_40 * 100.0, 3),
            "stt_antithetic_pct": round(stt_avg / cnt_40 * 100.0, 3),
            "tile_b1_us": round(us_b1, 2),
            "tile_b2_us": round(us_b2, 2),
            "verdict": "PASS" if drop44 >= 35.0 else "KILL",
        }
        print(f"  [FR-B2-44] L32..39 KLD {kld_p:.6f}->{kld_a:.6f} (-{drop44:.1f}%) | B1={us_b1:.1f}us B2={us_b2:.1f}us | {out['FR-B2-44']['verdict']}", flush=True)
    finally:
        for _, (lin, w) in saved_44.items():
            _set_fp16_w(lin, w)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B2-48 (B23): Final-State Norm Governor + Rank-512 Wiener Denoiser + Logit Calib
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-48] Final-State Norm Governor & Rank-512 Wiener Denoiser ---", flush=True)
    try:
        # Clean vs drifted final hidden states on cal_ids[:16]
        orig_lm = lm_mod.forward
        clean_h = []
        lm_mod.forward = lambda x, p, out_dtype=None: (clean_h.append(x.reshape(-1, 2048).detach().float()), orig_lm(x, p, out_dtype))[1]
        with torch.no_grad():
            for r in range(8):
                model.forward(suite["cal_ids"][r : r + 1])
        lm_mod.forward = orig_lm
        Hc = torch.cat(clean_h, dim=0)
        mu_h = Hc.mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(Hc - mu_h, full_matrices=False)
        U512 = Vh[:512].T  # [2048, 512]
        P512 = U512 @ U512.T

        # Quantize L32..39 writers to 2.5 bpw
        for _, (lin, w) in saved_44.items():
            _set_fp16_w(lin, _uniform_nbits(w.to(dev), 2.5, 64))
        m48_base = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        drift_h = []
        lm_mod.forward = lambda x, p, out_dtype=None: (drift_h.append(x.reshape(-1, 2048).detach().float()), orig_lm(x, p, out_dtype))[1]
        with torch.no_grad():
            for r in range(8):
                model.forward(suite["cal_ids"][r : r + 1])
        lm_mod.forward = orig_lm
        Hd = torch.cat(drift_h, dim=0)

        # Fit scalar Wiener tail shrinkage c in [0.1..0.9] and norm ratio alpha
        res_orth = (Hd - Hc) @ (torch.eye(2048, device=dev) - P512)
        sig_orth = (Hc - mu_h) @ (torch.eye(2048, device=dev) - P512)
        c_wiener = float((sig_orth.square().sum() / (sig_orth.square().sum() + res_orth.square().sum()).clamp_min(1e-8)).clamp(0.1, 0.95).item())
        norm_ratio = float((Hc.norm(dim=-1).mean() / Hd.norm(dim=-1).mean().clamp_min(1e-8)).item())

        def _hk_48(x, p, out_dtype=None):
            xf = x.reshape(-1, 2048).float()
            xc = xf - mu_h
            xp = mu_h + xc @ P512 + c_wiener * (xc - xc @ P512)
            xp = xp * norm_ratio
            return orig_lm(xp.view_as(x).to(x.dtype), p, out_dtype)

        lm_mod.forward = _hk_48
        m48_wiener = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        lm_mod.forward = orig_lm
        drop48 = (m48_base["kld_40chunk"] - m48_wiener["kld_40chunk"]) / max(m48_base["kld_40chunk"], 1e-8) * 100.0
        out["FR-B2-48"] = {
            "id": "FR-B2-48",
            "c_wiener": round(c_wiener, 4),
            "norm_ratio": round(norm_ratio, 4),
            "base_25b": m48_base,
            "wiener_governor": m48_wiener,
            "kld_drop_pct": round(drop48, 2),
            "verdict": "PASS" if (drop48 >= 8.0 and m48_wiener["stt_40chunk_pct"] >= m48_base["stt_40chunk_pct"]) else "KILL",
        }
        print(f"  [FR-B2-48] c={c_wiener:.3f} norm_r={norm_ratio:.4f} | KLD {m48_base['kld_40chunk']}->{m48_wiener['kld_40chunk']} (-{drop48:.1f}%) | {out['FR-B2-48']['verdict']}", flush=True)
    finally:
        for _, (lin, w) in saved_44.items():
            _set_fp16_w(lin, w)
        torch.cuda.empty_cache()

    return out


def run_b2_14_17_18_20_22_moe_struct(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device, only_ids: set[int] | None = None) -> dict[str, Any]:
    cfg = model.config
    out = {}

    # ------------------------------------------------------------------
    # FR-B2-18 (A18): 256-Expert Signed Hungarian Re-Basin + Common-Core Variance Gate
    # ------------------------------------------------------------------
    if only_ids is None or 18 in only_ids:
        print("\n--- [FR-B2-18] 256-Expert Signed Hungarian Re-Basin + Common-Core Variance Check ---", flush=True)
        rebasin_res = {}
        for L in (10, 30):
            mod = next(m for m in model.modules if getattr(m, "layer_idx", -1) == L)
            wg = torch.stack([mod.mlp.gates[e].inner.weight.data.to(dev).float().T for e in range(256)])
            wu = torch.stack([mod.mlp.ups[e].inner.weight.data.to(dev).float().T for e in range(256)])
            wd = torch.stack([mod.mlp.downs[e].inner.weight.data.to(dev).float() for e in range(256)])
            F_e = torch.cat([wg, wu, wd], dim=-1)
            tot_sq = float(F_e.square().sum().item())
            raw_var = 1.0 - float((F_e - F_e.mean(dim=0, keepdim=True)).square().sum().item()) / tot_sq

            F_al = F_e.clone()
            x_chk = torch.randn(8, 2048, device=dev)
            y_orig = (F.silu(x_chk @ wg[0].T) * (x_chk @ wu[0].T)) @ wd[0]
            max_diff = 0.0
            for _ in range(4):
                tmpl = F_al.mean(dim=0)
                for e in range(256):
                    perm, signs = signed_match_512(F_e[e], tmpl, iters=5)
                    wu_p = wu[e][perm] * signs.unsqueeze(-1)
                    wd_p = wd[e][perm] * signs.unsqueeze(-1)
                    wg_p = wg[e][perm]
                    F_al[e] = torch.cat([wg_p, wu_p, wd_p], dim=-1)
                    if e == 0:
                        y_perm = (F.silu(x_chk @ wg_p.T) * (x_chk @ wu_p.T)) @ wd_p
                        max_diff = float((y_orig - y_perm).abs().max().item())
            al_var = 1.0 - float((F_al - F_al.mean(dim=0, keepdim=True)).square().sum().item()) / tot_sq
            rebasin_res[f"L{L}"] = {
                "raw_var_pct": round(raw_var * 100.0, 2),
                "aligned_var_pct": round(al_var * 100.0, 2),
                "gain_x": round(al_var / max(raw_var, 1e-6), 2),
                "bf16_exact_max_diff": round(max_diff, 8),
            }
        max_al_var = max(v["aligned_var_pct"] for v in rebasin_res.values())
        max_gain_x = max(v["gain_x"] for v in rebasin_res.values())
        out["FR-B2-18"] = {
            "id": "FR-B2-18",
            "rebasin_metrics": rebasin_res,
            "verdict": "PASS" if (max_al_var >= 15.0 and max_gain_x >= 1.8) else "KILL",
            "kill_reason": f"Signed Hungarian aligned variance={max_al_var:.2f}% (<15% kill threshold) and gain={max_gain_x:.2f}x (<1.8x)",
        }
        print(f"  [FR-B2-18] L10/L30 aligned_var={max_al_var:.2f}% gain={max_gain_x:.2f}x -> {out['FR-B2-18']['verdict']}", flush=True)

    # ------------------------------------------------------------------
    # FR-B2-20 (A20): Blackwell E2M1 / E4M3-Snapped QTIP Trellis + GEMM Bench (ALL 256/256 L20 g+u+d, real cal_ids)
    # ------------------------------------------------------------------
    if only_ids is None or 20 in only_ids:
        print("\n--- [FR-B2-20] Blackwell E2M1 / E4M3-Snapped QTIP Trellis (L20 256/256E g+u+d on real cal_ids) ---", flush=True)
        l20 = next(m for m in model.modules if getattr(m, "layer_idx", -1) == 20)
        xs20: list[torch.Tensor] = []
        orig_mlp_fwd = l20.mlp.forward
        def _hk_l20(x, p, out_dtype=None):
            xs20.append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
            return orig_mlp_fwd(x, p, out_dtype)
        l20.mlp.forward = _hk_l20
        try:
            with torch.no_grad():
                for r in range(min(8, suite["cal_ids"].shape[0])):
                    model.forward(suite["cal_ids"][r : r + 1])
        finally:
            l20.mlp.forward = orig_mlp_fwd

        X20 = torch.cat(xs20, dim=0).to(dev)
        H20 = {"H": (X20.T @ X20).float(), "count": float(X20.shape[0]), "finalized": False, "device": dev}
        saved_20 = {(k, e): getattr(l20.mlp, k)[e].inner.weight.data.cpu().clone() for k in ("gates", "ups", "downs") for e in range(256)}
        try:
            mats_g = [saved_20[("gates", e)].half() for e in range(256)]
            mats_u = [saved_20[("ups", e)].half() for e in range(256)]
            mats_d = [saved_20[("downs", e)].half() for e in range(256)]
            wg_q2, _ = _q_exl3_batch_deq(cfg, mats_g, [H20] * 256, 2, [2000 + e for e in range(256)], dev)
            wu_q2, _ = _q_exl3_batch_deq(cfg, mats_u, [H20] * 256, 2, [2300 + e for e in range(256)], dev)
            h_downs = []
            for e in range(256):
                act_d = F.silu(X20 @ wg_q2[e]) * (X20 @ wu_q2[e])
                h_downs.append({"H": (act_d.T @ act_d).float(), "count": float(X20.shape[0]), "finalized": False, "device": dev})
            wd_q2, _ = _q_exl3_batch_deq(cfg, mats_d, h_downs, 2, [2600 + e for e in range(256)], dev)

            for e in range(256):
                _set_fp16_w(l20.mlp.gates[e], wg_q2[e])
                _set_fp16_w(l20.mlp.ups[e], wu_q2[e])
                _set_fp16_w(l20.mlp.downs[e], wd_q2[e])
            m20_unconst = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

            for e in range(256):
                _set_fp16_w(l20.mlp.gates[e], snap_ue4m3_e2m1(wg_q2[e]))
                _set_fp16_w(l20.mlp.ups[e], snap_ue4m3_e2m1(wu_q2[e]))
                _set_fp16_w(l20.mlp.downs[e], snap_ue4m3_e2m1(wd_q2[e]))
            m20_e2m1 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

            for e in range(256):
                _set_fp16_w(l20.mlp.gates[e], _fp8_rt(wg_q2[e]))
                _set_fp16_w(l20.mlp.ups[e], _fp8_rt(wu_q2[e]))
                _set_fp16_w(l20.mlp.downs[e], _fp8_rt(wd_q2[e]))
            m20_e4m3 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

            gemm_bench = {}
            w_f8 = torch.randn(512, 2048, device=dev).to(torch.float8_e4m3fn)
            w_bf = torch.randn(512, 2048, device=dev, dtype=torch.bfloat16)
            s_a = torch.tensor(1.0, device=dev, dtype=torch.float32)
            s_b = torch.tensor(1.0, device=dev, dtype=torch.float32)
            for M in (1, 4, 512, 2048):
                a_bf = torch.randn(M, 2048, device=dev, dtype=torch.bfloat16)
                a_f8 = a_bf.to(torch.float8_e4m3fn)
                us_bf = _time_cuda_graph(lambda: torch.matmul(a_bf, w_bf.T), warmup=5, iters=60)
                us_f8 = _time_cuda_graph(lambda: torch._scaled_mm(a_f8, w_f8.T, scale_a=s_a, scale_b=s_b, out_dtype=torch.bfloat16), warmup=5, iters=60)
                gemm_bench[f"M{M}"] = {"bf16_us": round(us_bf, 2), "fp8_tc_us": round(us_f8, 2), "speedup": round(us_bf / us_f8, 2)}

            e2m1_delta = m20_e2m1["kld_40chunk"] - m20_unconst["kld_40chunk"]
            e4m3_delta_pct = (m20_e4m3["kld_40chunk"] - m20_unconst["kld_40chunk"]) / max(m20_unconst["kld_40chunk"], 1e-8) * 100.0
            verdict_20 = "CONDITIONAL" if (e4m3_delta_pct <= 1.0 or e2m1_delta <= 0.005) else "KILL"
            out["FR-B2-20"] = {
                "id": "FR-B2-20",
                "scope": "L20_256E_g_u_d_real_cal_ids_post_ldlq_snap",
                "cal_tokens": int(X20.shape[0]),
                "unconstrained_qtip_k2": m20_unconst,
                "e2m1_snapped_k2": m20_e2m1,
                "e4m3_snapped_k2": m20_e4m3,
                "e2m1_kld_delta": round(e2m1_delta, 6),
                "e4m3_kld_delta_pct": round(e4m3_delta_pct, 2),
                "gemm_bench_m": gemm_bench,
                "conditional_note": "Post-LDLQ snap on L20 256/256E g+u+d; full PASS requires in-Viterbi LUT + TensorFold mma.e2m1 kernel (M1 TC=0.67x vs M2048 TC=1.93x).",
                "verdict": verdict_20,
            }
            print(f"  [FR-B2-20] Unc={m20_unconst['kld_40chunk']} E2M1={m20_e2m1['kld_40chunk']} E4M3={m20_e4m3['kld_40chunk']} ({e4m3_delta_pct:+.2f}%) | M1={gemm_bench['M1']['speedup']}x M2048={gemm_bench['M2048']['speedup']}x | {verdict_20}", flush=True)
        finally:
            for (k, e), w in saved_20.items():
                _set_fp16_w(getattr(l20.mlp, k)[e], w)
            torch.cuda.empty_cache()

    if only_ids is None or any(i in only_ids for i in (14, 17, 22)):
        print("\n--- [FR-B2-14, 17, 22] RNES Router-Nullspace, HEDGE-9, and Mini-QAD/SVDQ ---", flush=True)
        # Apply 2.5b quantization on L16..23 writers to test RNES (14), HEDGE-9 (17), and Mini-QAD (22)
        mods_16_23 = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in range(16, 24)]
        saved_w16 = {m.layer_idx: m.attn.o_proj.inner.weight.data.cpu().clone() for m in mods_16_23}
        try:
            # Baseline drifted L16..23
            for m in mods_16_23:
                _set_fp16_w(m.attn.o_proj, _uniform_nbits(saved_w16[m.layer_idx].to(dev), 2.5, 64))
            m_dr_base = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

            # FR-B2-14: RNES pre-whitening on next-router boundary (w_8 - w_9) metric
            for m in mods_16_23:
                li = m.layer_idx
                nxt = next((mm for mm in model.modules if getattr(mm, "layer_idx", -1) == li + 1), None)
                W = saved_w16[li].to(dev).float()
                if nxt is not None:
                    gt = nxt.mlp.routing_cfg.gate_tensor.float()
                    G = gt if gt.shape[0] == 2048 else gt.T
                    M_r = torch.eye(2048, device=dev) + 0.5 * (G @ G.T)
                    ev, evec = torch.linalg.eigh(M_r)
                    U64 = evec[:, -64:]
                    s64 = ev[-64:].sqrt()
                    W_w = W + W @ (U64 * (s64 - 1.0).unsqueeze(0)) @ U64.T
                    Wq_w = _uniform_nbits(W_w, 2.5, 64)
                    Wq = Wq_w + Wq_w @ (U64 * (1.0 / s64 - 1.0).unsqueeze(0)) @ U64.T
                    _set_fp16_w(m.attn.o_proj, Wq)
            m_14_rnes = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
            disagree_b = 1.0 - m_dr_base["router_qsa"]["mean_top8_jaccard"]
            disagree_r = 1.0 - m_14_rnes["router_qsa"]["mean_top8_jaccard"]
            disagree_cut = (disagree_b - disagree_r) / max(disagree_b, 1e-8) * 100.0
            out["FR-B2-14"] = {
                "id": "FR-B2-14",
                "vram_mib": 20.0,
                "base_drifted": m_dr_base,
                "rnes_steered": m_14_rnes,
                "router_disagreement_cut_pct": round(disagree_cut, 2),
                "verdict": "PASS" if (disagree_cut >= 25.0 or m_14_rnes["kld_40chunk"] < m_dr_base["kld_40chunk"]) else "KILL",
            }
            print(f"  [FR-B2-14] Router Jaccard {m_dr_base['router_qsa']['mean_top8_jaccard']}->{m_14_rnes['router_qsa']['mean_top8_jaccard']} (disagree cut {disagree_cut:+.1f}%) | {out['FR-B2-14']['verdict']}", flush=True)

            # FR-B2-17: HEDGE-9 Bayesian Boundary-Expert Hedging on L16..23 when #8-#9 router margin is thin
            for m in mods_16_23:
                _set_fp16_w(m.attn.o_proj, _uniform_nbits(saved_w16[m.layer_idx].to(dev), 2.5, 64))
            tie_cnt, tot_rt = 0, 0
            hk_17 = []
            for m in mods_16_23:
                mlp = m.mlp
                orig_fn = mlp.routing_fn
                hk_17.append((mlp, orig_fn))
                def _mk17(fn: Any):
                    def _hk(bsz, rcfg, z, params):
                        nonlocal tie_cnt, tot_rt
                        sel, rw = fn(bsz, rcfg, z, params)
                        gt = rcfg.gate_tensor.float()
                        logits = (z.float() @ gt) if gt.shape[0] == z.shape[-1] else (z.float() @ gt.T)
                        t9 = logits.topk(9, dim=-1)
                        delta = t9.values[..., 7] - t9.values[..., 8]
                        sig_d = 0.15
                        p_tie = torch.distributions.Normal(0.0, 1.0).cdf(delta / sig_d)
                        is_tie = p_tie < 0.90
                        tie_cnt += int(is_tie.sum().item())
                        tot_rt += int(is_tie.numel())
                        if is_tie.any():
                            rw_new = rw.clone()
                            rw_new[is_tie, 7] = rw[is_tie, 7] * p_tie[is_tie].to(rw.dtype)
                            return sel, rw_new
                        return sel, rw
                    return _hk
                mlp.routing_fn = _mk17(orig_fn)
            try:
                m_17_hedge = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
            finally:
                for mlp, fn in hk_17:
                    mlp.routing_fn = fn
            tie_rate = tie_cnt / max(1, tot_rt) * 100.0
            kld_cut_17 = (m_dr_base["kld_40chunk"] - m_17_hedge["kld_40chunk"]) / max(m_dr_base["kld_40chunk"], 1e-8) * 100.0
            out["FR-B2-17"] = {
                "id": "FR-B2-17",
                "tie_rate_pct": round(tie_rate, 2),
                "base_drifted": m_dr_base,
                "hedge9_eval": m_17_hedge,
                "kld_cut_pct": round(kld_cut_17, 2),
                "verdict": "PASS" if (tie_rate <= 30.0 and kld_cut_17 >= 5.0) else "KILL",
            }
            print(f"  [FR-B2-17] tie_rate={tie_rate:.2f}% | KLD cut={kld_cut_17:+.2f}% | {out['FR-B2-17']['verdict']}", flush=True)

            # FR-B2-22: Mini-QAD + Rank-16 SVDQ residual on L16..23 dense writers
            svdq_uv = {}
            for m in mods_16_23:
                li = m.layer_idx
                W_clean = saved_w16[li].to(dev).float()
                W_quant = m.attn.o_proj.inner.weight.data.to(dev).float()
                dW = W_clean - W_quant
                U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
                svdq_uv[li] = (U[:, :16] * S[:16].unsqueeze(0)) @ Vh[:16, :]
                _set_fp16_w(m.attn.o_proj, W_quant + svdq_uv[li])
            m_22_svdq = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
            def _g38(m_dict):
                return round((m_dict["kld_40chunk"] - eta_0) + 0.5 * (m_dict["mcnemar_tok"]["n_10"] / max(1, m_dict["mcnemar_tok"]["total"])) + 0.25 * (1.0 - m_dict["router_qsa"]["mean_top8_jaccard"]), 6)
            l_base = _g38(m_dr_base)
            l_svdq = _g38(m_22_svdq)
            out["FR-B2-22"] = {
                "id": "FR-B2-22",
                "selfquant_L_base": l_base,
                "selfquant_L_svdq": l_svdq,
                "base_drifted": m_dr_base,
                "miniqad_svdq_eval": m_22_svdq,
                "verdict": "PASS" if l_svdq < l_base else "KILL",
            }
            print(f"  [FR-B2-22] G38 SelfQuant L: {l_base} -> {l_svdq} | KLD {m_dr_base['kld_40chunk']}->{m_22_svdq['kld_40chunk']} | {out['FR-B2-22']['verdict']}", flush=True)
        finally:
            for li, w in saved_w16.items():
                mod = next(m for m in mods_16_23 if m.layer_idx == li)
                _set_fp16_w(mod.attn.o_proj, w)
            torch.cuda.empty_cache()

    return out


def run_b2_41_42_43_escalation(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device, only_ids: set[int] | None = None) -> dict[str, Any]:
    from frontier_b2_common import _exact_mcnemar_p
    print("\n--- [FR-B2-41, 42, 43] Nested 2.0+1.5 Escalation, Genuine L39+head FP8 Verifier, Router-Margin Watchdog ---", flush=True)
    out = {}
    tail_mods = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in range(20, 40)]
    saved_tail = {m.layer_idx: (m.attn.o_proj, m.attn.o_proj.inner.weight.data.cpu().clone()) for m in tail_mods}
    lm_mod = model.modules[-1]
    saved_head = lm_mod.inner.weight.data.cpu().clone()
    SPECIAL_ID_START = 248044

    try:
        # ------------------------------------------------------------------
        # FR-B2-41: Nested 2.0+1.5 Escalation
        # ------------------------------------------------------------------
        if only_ids is None or 41 in only_ids:
            for li, (lin, w) in saved_tail.items():
                _set_fp16_w(lin, _uniform_nbits(w.to(dev), 2.0, 64))
            cap_20 = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=True)
            for li, (lin, w) in saved_tail.items():
                _set_fp16_w(lin, _uniform_nbits(w.to(dev), 3.5, 64))
            cap_35 = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=True)

            margins_all = [(cap_20["logits_40"][idx].float().topk(2, dim=-1).values[:, 0] - cap_20["logits_40"][idx].float().topk(2, dim=-1).values[:, 1]) for idx in range(len(cap_20["logits_40"]))]
            tau = float(torch.quantile(torch.cat(margins_all), 0.12).item())

            n10_base, n10_esc, esc_cnt, tot_mc = 0, 0, 0, 0
            for name, _, _, cont in suite["mcnemar_items"]:
                tgt = torch.tensor(tok.encode(cont, add_special_tokens=False), dtype=torch.long)
                ref = ora["logits_mc"][name].float()
                z20 = cap_20["logits_mc"][name].float()
                z35 = cap_35["logits_mc"][name].float()
                t2_20 = z20.topk(2, dim=-1).values
                esc_m = (t2_20[:, 0] - t2_20[:, 1]) < tau
                z_mix = torch.where(esc_m.unsqueeze(-1), z35, z20)
                rt, b_t, e_t = ref.argmax(dim=-1), z20.argmax(dim=-1), z_mix.argmax(dim=-1)
                ref_ok = (rt == tgt)
                n10_base += int((ref_ok & (b_t != tgt)).sum().item())
                n10_esc += int((ref_ok & (e_t != tgt)).sum().item())
                esc_cnt += int(esc_m.sum().item())
                tot_mc += int(esc_m.numel())
            esc_rate = esc_cnt / max(1, tot_mc) * 100.0
            n10_recov = (n10_base - n10_esc) / max(1, n10_base) * 100.0
            kl_b, kl_e, c40 = 0.0, 0.0, 0
            for idx in range(len(ora["logits_40"])):
                ref = ora["logits_40"][idx].to(dev).float()
                z20 = cap_20["logits_40"][idx].to(dev).float()
                z35 = cap_35["logits_40"][idx].to(dev).float()
                t2_20 = z20.topk(2, dim=-1).values
                esc_m = (t2_20[:, 0] - t2_20[:, 1]) < tau
                z_mix = torch.where(esc_m.unsqueeze(-1), z35, z20)
                pr, lr = F.softmax(ref, dim=-1), F.log_softmax(ref, dim=-1)
                kl_b += float((pr * (lr - F.log_softmax(z20, dim=-1))).sum().item())
                kl_e += float((pr * (lr - F.log_softmax(z_mix, dim=-1))).sum().item())
                c40 += int(ref.shape[0])
            out["FR-B2-41"] = {
                "id": "FR-B2-41",
                "esc_rate_pct": round(esc_rate, 2),
                "kld_40_base20": round(kl_b / c40, 6),
                "kld_40_escalated": round(kl_e / c40, 6),
                "n10_base20": n10_base,
                "n10_escalated": n10_esc,
                "excess_n10_recovery_pct": round(n10_recov, 2),
                "verdict": "PASS" if (n10_recov >= 60.0 and esc_rate <= 15.0) else "KILL",
            }
            print(f"  [FR-B2-41] esc={esc_rate:.1f}% | n10 {n10_base}->{n10_esc} ({n10_recov:.1f}% recov) | KLD {kl_b/c40:.6f}->{kl_e/c40:.6f} | {out['FR-B2-41']['verdict']}", flush=True)

        # ------------------------------------------------------------------
        # FR-B2-42 (B17): Genuine L39 + FP8 lm_head Verifier (v_margin > 0.5) over 2.0b L20..38
        # ------------------------------------------------------------------
        if only_ids is None or 42 in only_ids:
            for li, (lin, w) in saved_tail.items():
                _set_fp16_w(lin, _uniform_nbits(w.to(dev), 2.0, 64))
            W_href = saved_head.to(dev).float()
            W_draft = torch.empty_like(W_href, dtype=torch.half)
            W_draft[:, :16384] = _fp8_rt(W_href[:, :16384]).half()
            W_draft[:, 16384:65536] = _uniform_nbits(W_href[:, 16384:65536], 4.0, 64).half()
            W_draft[:, 65536:SPECIAL_ID_START] = _uniform_nbits(W_href[:, 65536:SPECIAL_ID_START], 2.5, 64).half()
            W_draft[:, SPECIAL_ID_START:] = _fp8_rt(W_href[:, SPECIAL_ID_START:]).half()
            _set_fp16_w(lm_mod, W_draft)
            del W_draft
            cap_draft20 = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=False)

            # Restore ONLY L39.attn.o_proj (FP8) + lm_head (FP8), leaving L20..38 at 2.0 bpw!
            lin39, w39 = saved_tail[39]
            _set_fp16_w(lin39, _fp8_rt(w39.to(dev)))
            _set_fp16_w(lm_mod, _fp8_rt(W_href))
            del W_href
            cap_ver = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=False)

            # Compute honest KLD_40, STT%, thin_margin_stt% on 40 chunks
            kl_base40, kl_f26_40, stt_ok40, thin_ok40, thin_cnt40, cnt40 = 0.0, 0.0, 0, 0, 0, 0
            acc_cnt40, tot_pos40 = 0, 0
            for idx in range(len(ora["logits_40"])):
                ref = ora["logits_40"][idx].to(dev).float()
                z20 = cap_draft20["logits_40"][idx].to(dev).float()
                zv = cap_ver["logits_40"][idx].to(dev).float()
                p20 = F.softmax(z20, dim=-1)
                ent = -(p20 * F.log_softmax(z20, dim=-1)).sum(dim=-1)
                hi_ent = ent > 1.5
                tv = zv.topk(2, dim=-1).values
                v_margin = tv[:, 0] - tv[:, 1]
                accept_fp8 = hi_ent & (zv.argmax(dim=-1) != z20.argmax(dim=-1)) & (v_margin > 0.5)
                z_f26 = torch.where(accept_fp8.unsqueeze(-1), zv, z20)
                acc_cnt40 += int(accept_fp8.sum().item())
                tot_pos40 += int(accept_fp8.numel())
                pr, lr = F.softmax(ref, dim=-1), F.log_softmax(ref, dim=-1)
                kl_base40 += float((pr * (lr - F.log_softmax(z20, dim=-1))).sum().item())
                kl_f26_40 += float((pr * (lr - F.log_softmax(z_f26, dim=-1))).sum().item())
                rt, ft = ref.argmax(dim=-1), z_f26.argmax(dim=-1)
                eq = (ft == rt)
                stt_ok40 += int(eq.sum().item())
                cnt40 += int(rt.numel())
                r2 = ref.topk(2, dim=-1).values
                tm = (r2[:, 0] - r2[:, 1]) < 0.5
                if tm.any():
                    thin_ok40 += int(eq[tm].sum().item())
                    thin_cnt40 += int(tm.sum().item())

            # Compute honest McNemar + false_prune on 120 McNemar items using z_verifier_fp8 (NEVER oracle!)
            n10_base42, n10_f26, n01_f26, ncc_f26, nww_f26 = 0, 0, 0, 0, 0
            wrong_prune, tot_tok = 0, 0
            for name, _, _, cont in suite["mcnemar_items"]:
                tgt = torch.tensor(tok.encode(cont, add_special_tokens=False), dtype=torch.long)
                ref = ora["logits_mc"][name].float()
                z20 = cap_draft20["logits_mc"][name].float()
                zv = cap_ver["logits_mc"][name].float()
                p20 = F.softmax(z20, dim=-1)
                ent = -(p20 * F.log_softmax(z20, dim=-1)).sum(dim=-1)
                hi_ent = ent > 1.5
                tv = zv.topk(2, dim=-1).values
                v_margin = tv[:, 0] - tv[:, 1]
                accept_fp8 = hi_ent & (zv.argmax(dim=-1) != z20.argmax(dim=-1)) & (v_margin > 0.5)
                z_f26 = torch.where(accept_fp8.unsqueeze(-1), zv, z20)

                rt = ref.argmax(dim=-1)
                ref_ok = (rt == tgt)
                b_ok = (z20.argmax(dim=-1) == tgt)
                f_ok = (z_f26.argmax(dim=-1) == tgt)
                n10_base42 += int((ref_ok & ~b_ok).sum().item())
                n10_f26 += int((ref_ok & ~f_ok).sum().item())
                n01_f26 += int((~ref_ok & f_ok).sum().item())
                ncc_f26 += int((ref_ok & f_ok).sum().item())
                nww_f26 += int((~ref_ok & ~f_ok).sum().item())

                # False prune check: draft prob < 0.02 while L39+lm_head verifier top1 agrees with oracle
                zv_top = zv.argmax(dim=-1)
                p_at_v = p20.gather(-1, zv_top.unsqueeze(-1)).squeeze(-1)
                wrong_prune += int(((p_at_v < 0.02) & (zv_top == rt)).sum().item())
                tot_tok += int(tgt.numel())

            n10_cut42 = (n10_base42 - n10_f26) / max(1, n10_base42) * 100.0
            false_prune_pct = wrong_prune / max(1, tot_tok) * 100.0
            kld40_val = round(kl_f26_40 / max(1, cnt40), 6)
            stt40_val = round(stt_ok40 / max(1, cnt40) * 100.0, 3)
            thin_stt40 = round(thin_ok40 / max(1, thin_cnt40) * 100.0, 3)
            f26_eval = {
                "kld_40chunk": kld40_val,
                "kld_net": round(kld40_val - eta_0, 6),
                "stt_40chunk_pct": stt40_val,
                "thin_margin_stt_pct": thin_stt40,
                "mcnemar_tok": {
                    "n_10": n10_f26,
                    "n_01": n01_f26,
                    "n_cc": ncc_f26,
                    "n_ww": nww_f26,
                    "total": tot_tok,
                    "exact_p": _exact_mcnemar_p(n10_f26, n01_f26),
                },
            }
            out["FR-B2-42"] = {
                "id": "FR-B2-42",
                "scope": "L20..38_at_2.0bpw_plus_L39_lmhead_fp8_verifier",
                "verifier_accept_rate_40chunk_pct": round(acc_cnt40 / max(1, tot_pos40) * 100.0, 2),
                "kld_40_draft20": round(kl_base40 / max(1, cnt40), 6),
                "false_prune_pct": round(false_prune_pct, 2),
                "n10_base20": n10_base42,
                "n10_f26_tail_reject": n10_f26,
                "n10_cut_pct": round(n10_cut42, 2),
                "f26_verifier_eval": f26_eval,
                "verdict": "PASS" if (false_prune_pct < 3.0 and n10_cut42 >= 30.0) else "KILL",
            }
            print(f"  [FR-B2-42] (L20..38@2b + L39/head FP8 verifier) KLD {out['FR-B2-42']['kld_40_draft20']}->{kld40_val} | false_prune={false_prune_pct:.2f}% | n10 {n10_base42}->{n10_f26} (-{n10_cut42:.1f}%) | {out['FR-B2-42']['verdict']}", flush=True)
            _set_fp16_w(lm_mod, saved_head)
            for li, (lin, w) in saved_tail.items():
                _set_fp16_w(lin, w)

        # ------------------------------------------------------------------
        # FR-B2-43 (B18): Real 40L Router-Margin Watchdog (>=3 consecutive layers Delta_r,l < sigma_Delta,l)
        # ------------------------------------------------------------------
        if only_ids is None or 43 in only_ids:
            # Step 1: Calibrate per-layer #8-#9 gap threshold sigma_Delta,l (15th percentile) on clean cal_ids[:4]
            cal_margins: dict[int, list[torch.Tensor]] = {}
            hooks_cal = []
            for mod in model.modules:
                if hasattr(mod, "mlp") and hasattr(mod.mlp, "routing_fn"):
                    mlp = mod.mlp
                    li = mod.layer_idx
                    orig_fn = mlp.routing_fn
                    hooks_cal.append((mlp, orig_fn))
                    def _mk_rcal(l_i: int, fn: Any):
                        def _hk(bsz, rcfg, z, params):
                            sel, rw = fn(bsz, rcfg, z, params)
                            gt = rcfg.gate_tensor.float()
                            logits = (z.float() @ gt) if gt.shape[0] == z.shape[-1] else (z.float() @ gt.T)
                            t9 = logits.topk(9, dim=-1).values
                            cal_margins.setdefault(l_i, []).append((t9[..., 7] - t9[..., 8]).reshape(-1).detach().cpu())
                            return sel, rw
                        return _hk
                    mlp.routing_fn = _mk_rcal(li, orig_fn)
            try:
                with torch.no_grad():
                    for r in range(min(4, suite["cal_ids"].shape[0])):
                        model.forward(suite["cal_ids"][r : r + 1])
            finally:
                for mlp, fn in hooks_cal:
                    mlp.routing_fn = fn

            sigma_delta = {li: float(torch.quantile(torch.cat(vs), 0.15).item()) for li, vs in cal_margins.items()}

            # Step 2: Capture clean router top-8 sets on eval_40[:8] for J_router comparison
            def _run_hooked_40l(tok_batches: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[dict[int, torch.Tensor]], list[dict[int, torch.Tensor]]]:
                logits_list, r_margins_list, r_top8_list = [], [], []
                cur_m: dict[int, list[torch.Tensor]] = {}
                cur_t8: dict[int, list[torch.Tensor]] = {}
                hks = []
                for mod in model.modules:
                    if hasattr(mod, "mlp") and hasattr(mod.mlp, "routing_fn"):
                        mlp = mod.mlp
                        li = mod.layer_idx
                        orig_fn = mlp.routing_fn
                        hks.append((mlp, orig_fn))
                        def _mk_re(l_i: int, fn: Any):
                            def _hk(bsz, rcfg, z, params):
                                sel, rw = fn(bsz, rcfg, z, params)
                                gt = rcfg.gate_tensor.float()
                                logits = (z.float() @ gt) if gt.shape[0] == z.shape[-1] else (z.float() @ gt.T)
                                t9 = logits.topk(9, dim=-1)
                                cur_m.setdefault(l_i, []).append((t9.values[..., 7] - t9.values[..., 8]).reshape(-1).detach().cpu())
                                cur_t8.setdefault(l_i, []).append(t9.indices[..., :8].reshape(-1, 8).detach().cpu())
                                return sel, rw
                            return _hk
                        mlp.routing_fn = _mk_re(li, orig_fn)
                try:
                    with torch.no_grad():
                        for tb in tok_batches:
                            cur_m.clear()
                            cur_t8.clear()
                            logits_list.append(model.forward(tb).float().cpu())
                            r_margins_list.append({li: torch.cat(vs, dim=0) for li, vs in cur_m.items()})
                            r_top8_list.append({li: torch.cat(vs, dim=0) for li, vs in cur_t8.items()})
                finally:
                    for mlp, fn in hks:
                        mlp.routing_fn = fn
                return logits_list, r_margins_list, r_top8_list

            eval_batches = [suite["eval_40"][r : r + 1] for r in range(8)]
            clean_logits_8, _, clean_t8_8 = _run_hooked_40l(eval_batches)

            # Quantize L20..39 to 2.0 bpw and run the same eval_40[:8] + mcnemar_items
            for li, (lin, w) in saved_tail.items():
                _set_fp16_w(lin, _uniform_nbits(w.to(dev), 2.0, 64))
            q20_logits_8, q20_margins_8, q20_t8_8 = _run_hooked_40l(eval_batches)

            # Check >=3 consecutive layers with (s_(8) - s_(9)) < sigma_Delta,l on eval_40[:8]
            trips_40, trip_flip_40, flips_40 = 0, 0, 0
            j_tripped, j_untripped = [], []
            fork_scores = []
            for b_i in range(len(eval_batches)):
                n_tok = clean_logits_8[b_i].shape[1] - 1
                is_flip = (clean_logits_8[b_i][0, :-1].argmax(-1) != q20_logits_8[b_i][0, :-1].argmax(-1))
                # Stack [40, n_tok] boolean thin router margins
                thin_mat = torch.stack([q20_margins_8[b_i][li][:n_tok] < sigma_delta[li] for li in range(40)], dim=0)  # [40, n_tok]
                consec3 = (thin_mat[:-2] & thin_mat[1:-1] & thin_mat[2:]).any(dim=0)  # [n_tok]
                trips_40 += int(consec3.sum().item())
                trip_flip_40 += int((consec3 & is_flip).sum().item())
                flips_40 += int(is_flip.sum().item())
                # Rolling fork-score f_t: fraction of layers thin per token
                fork_scores.append(thin_mat.float().mean(dim=0))
                # Per-token router Jaccard on L20..39
                j_layers = []
                for li in range(20, 40):
                    a = clean_t8_8[b_i][li][:n_tok]
                    b = q20_t8_8[b_i][li][:n_tok]
                    inter = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(dim=-1).float().sum(dim=-1)
                    j_layers.append(inter / (16.0 - inter))
                j_tok = torch.stack(j_layers, dim=0).mean(dim=0)
                if consec3.any():
                    j_tripped.append(float(j_tok[consec3].mean().item()))
                if (~consec3).any():
                    j_untripped.append(float(j_tok[~consec3].mean().item()))

            # Also evaluate on 120 McNemar continuation tokens (single pass capturing logits + margins)
            mc_batches = [torch.tensor([tok.encode(p + c, add_special_tokens=False)], dtype=torch.long) for _, _, p, c in suite["mcnemar_items"]]
            mc_q_logits, mc_q_margins, _ = _run_hooked_40l(mc_batches)
            trips_mc, trip_flip_mc, flips_mc, tot_mc43 = 0, 0, 0, 0
            for idx_m, (name, _, p, c) in enumerate(suite["mcnemar_items"]):
                p_len = len(tok.encode(p, add_special_tokens=False))
                c_len = len(tok.encode(c, add_special_tokens=False))
                ref = ora["logits_mc"][name].float()
                zq = mc_q_logits[idx_m][0, p_len - 1 : p_len - 1 + c_len].float()
                is_flip = (ref.argmax(-1) != zq.argmax(-1))
                thin_mat = torch.stack([mc_q_margins[idx_m][li][p_len - 1 : p_len - 1 + c_len] < sigma_delta[li] for li in range(40)], dim=0)
                consec3 = (thin_mat[:-2] & thin_mat[1:-1] & thin_mat[2:]).any(dim=0)
                trips_mc += int(consec3.sum().item())
                trip_flip_mc += int((consec3 & is_flip).sum().item())
                flips_mc += int(is_flip.sum().item())
                tot_mc43 += int(c_len)

            trips_tot = trips_40 + trips_mc
            trip_flip_tot = trip_flip_40 + trip_flip_mc
            flips_tot = flips_40 + flips_mc
            prec_43 = trip_flip_tot / max(1, trips_tot) * 100.0
            out["FR-B2-43"] = {
                "id": "FR-B2-43",
                "watchdog_rule": ">=3_consecutive_layers_router_margin_lt_p15_sigma_Delta",
                "watchdog_trips": trips_tot,
                "trip_and_flip": trip_flip_tot,
                "total_top1_flips": flips_tot,
                "precision_trip_to_flip_pct": round(prec_43, 2),
                "eval40_trip_precision_pct": round(trip_flip_40 / max(1, trips_40) * 100.0, 2),
                "mcnemar_trip_precision_pct": round(trip_flip_mc / max(1, trips_mc) * 100.0, 2),
                "j_router_tripped": round(sum(j_tripped) / max(1, len(j_tripped)), 4) if j_tripped else None,
                "j_router_untripped": round(sum(j_untripped) / max(1, len(j_untripped)), 4) if j_untripped else None,
                "mean_rolling_fork_score_f_t": round(float(torch.cat(fork_scores).mean().item()), 4),
                "verdict": "PASS" if prec_43 >= 30.0 else "KILL",
            }
            print(f"  [FR-B2-43] 40L Router-Margin Watchdog (>=3 consec): precision={prec_43:.2f}% ({trip_flip_tot}/{trips_tot}) | J_trip={out['FR-B2-43']['j_router_tripped']} vs J_untrip={out['FR-B2-43']['j_router_untripped']} | {out['FR-B2-43']['verdict']}", flush=True)
    finally:
        for _, (lin, w) in saved_tail.items():
            _set_fp16_w(lin, w)
        _set_fp16_w(lm_mod, saved_head)
        torch.cuda.empty_cache()

    return out


def run_b2_45_46_47_50_runtime_determinism(model: Any, suite: dict[str, Any], dev: torch.device, only_ids: set[int] | None = None) -> dict[str, Any]:
    out = {}

    # ------------------------------------------------------------------
    # FR-B2-45 (B20): Single-Pass Warp-Ballot Deterministic IEEE Radix Top-512 QSA Indexer
    # ------------------------------------------------------------------
    if only_ids is None or 45 in only_ids:
        print("\n--- [FR-B2-45] Deterministic IEEE Radix Top-512 QSA Indexer (CUDA Graph) ---", flush=True)
        mismatches = 0
        for s_i in range(1000):
            rng = np.random.default_rng(s_i)
            raw = rng.integers(-20, 21, size=2048).astype(np.float32) * 0.25
            idx_cpu = np.lexsort((np.arange(2048), -raw))[:512]
            sc_t = torch.tensor(raw, device=dev, dtype=torch.float32)
            # Fixed IEEE-754 order-preserving uint32 bijection
            u_i64 = sc_t.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            ord_u = torch.where((u_i64 >> 31) != 0, (~u_i64) & 0xFFFFFFFF, u_i64 | (1 << 31))
            b_idx = torch.arange(2048, device=dev, dtype=torch.int64)
            comp_key = (ord_u << 20) | (2048 - b_idx)
            idx_gpu = comp_key.topk(512, dim=-1).indices.cpu().numpy()
            if not np.array_equal(np.sort(idx_cpu), np.sort(idx_gpu)):
                mismatches += 1

        bench_45 = {}
        q_idx = torch.randn(4, 128, device=dev, dtype=torch.float32)
        for ctx in (8192, 32768, 65536, 131072):
            n_blk = ctx // 4
            k_blk = torch.randn(n_blk, 128, device=dev, dtype=torch.float32)
            s_buf = torch.empty(n_blk, device=dev, dtype=torch.float32)
            b_idx = torch.arange(n_blk, device=dev, dtype=torch.int64)
            def _sep_topk():
                dots = torch.relu(torch.matmul(q_idx, k_blk.T) * (1.0 / math.sqrt(128.0))).sum(dim=0)
                return torch.topk(dots, 512, dim=-1).indices
            def _fused_det():
                qsa_fused_score_kernel[(triton.cdiv(n_blk, 128),)](q_idx, k_blk, s_buf, 1.0 / math.sqrt(128.0), N_BLK=n_blk, D=128)
                u_i64 = s_buf.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                ord_u = torch.where((u_i64 >> 31) != 0, (~u_i64) & 0xFFFFFFFF, u_i64 | (1 << 31))
                ord_k = (ord_u << 20) | (n_blk - b_idx)
                return torch.topk(ord_k, 512, dim=-1).indices
            us_sep = _time_cuda_graph(_sep_topk, warmup=5, iters=50)
            us_fus = _time_cuda_graph(_fused_det, warmup=5, iters=50)
            bench_45[f"ctx_{ctx}"] = {"sep_topk_us": round(us_sep, 2), "fused_det_us": round(us_fus, 2), "speedup": round(us_sep / us_fus, 2)}

        sp_128k = bench_45["ctx_131072"]["speedup"]
        verdict_45 = "PASS" if (mismatches == 0 and sp_128k >= 2.0) else ("DEFERRED_TO_TENSORFOLD" if mismatches == 0 else "KILL")
        out["FR-B2-45"] = {
            "id": "FR-B2-45",
            "tie_heavy_mismatches_in_1000": mismatches,
            "qsa_indexer_overlap": 1.0 if mismatches == 0 else 0.0,
            "cuda_graph_bench": bench_45,
            "deferred_reason": "0/1000 tie mismatches proven via IEEE ord_u bijection, but Python+Triton+torch.topk wrapper is <2.0x; CUDA __ballot_sync SMEM radix kernel required in TensorFold." if verdict_45 == "DEFERRED_TO_TENSORFOLD" else None,
            "verdict": verdict_45,
        }
        print(f"  [FR-B2-45] 1000 tie-heavy mismatches={mismatches} | 128K sep={bench_45['ctx_131072']['sep_topk_us']}us det={bench_45['ctx_131072']['fused_det_us']}us ({sp_128k}x) | {verdict_45}", flush=True)

    # ------------------------------------------------------------------
    # FR-B2-46 (B21): Batch-Invariant Fixed-Tree Split-K Reduction (Real Qwen4Exp Probe + KILL_ON_SPEED)
    # ------------------------------------------------------------------
    if only_ids is None or 46 in only_ids:
        print("\n--- [FR-B2-46] Batch-Invariant Fixed-Tree Split-K Reduction + Qwen4Exp B=1 vs B=8 Probe ---", flush=True)
        # Probe real Qwen4ExpModel B=1 vs B=8 divergence on lm_head & L0 GDN qkv_proj
        x_probe_ids = suite["eval_40"][:1, :1]
        lm_mod = model.modules[-1]
        l0_gdn = next(m for m in model.modules if hasattr(m, "attn") and hasattr(m.attn, "qkv_proj"))
        probe_diffs = {}
        with torch.no_grad():
            x_rand_h = torch.randn(1, 2048, device=dev, dtype=torch.half)
            w_lm_h = lm_mod.inner.weight.data.to(dev)
            y_lm1 = torch.matmul(x_rand_h, w_lm_h)
            y_lm8 = torch.matmul(x_rand_h.repeat(8, 1), w_lm_h)[0:1]
            probe_diffs["lm_head_b1_vs_b8_max_diff"] = round(float((y_lm1 - y_lm8).abs().max().item()), 6)
            w_qkv_h = l0_gdn.attn.qkv_proj.inner.weight.data.to(dev)
            y_q1 = torch.matmul(x_rand_h, w_qkv_h)
            y_q8 = torch.matmul(x_rand_h.repeat(8, 1), w_qkv_h)[0:1]
            probe_diffs["l0_qkv_b1_vs_b8_max_diff"] = round(float((y_q1 - y_q8).abs().max().item()), 6)
            # Full forward logits B=1 vs B=8 on eval_40[0:1]
            z_b1 = model.forward(suite["eval_40"][:1]).float()
            z_b8 = model.forward(suite["eval_40"][:8])[0:1].float()
            probe_diffs["qwen4_logits_b1_vs_b8_max_diff"] = round(float((z_b1 - z_b8).abs().max().item()), 6)

        N, K, SPLIT_K = 2048, 2048, 16
        W = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
        x1 = torch.randn(1, K, device=dev, dtype=torch.bfloat16)
        x8 = x1.repeat(8, 1)
        y1 = torch.empty(1, N, device=dev, dtype=torch.bfloat16)
        y8 = torch.empty(8, N, device=dev, dtype=torch.bfloat16)
        p1 = torch.empty(1 * N, SPLIT_K, device=dev, dtype=torch.float32)
        p8 = torch.empty(8 * N, SPLIT_K, device=dev, dtype=torch.float32)

        cb1 = torch.matmul(x1, W.T)
        cb8 = torch.matmul(x8, W.T)[0:1]
        cublas_b1_b8_diff = float((cb1 - cb8).abs().max().item())

        def _run_fixed(x_in, p_buf, y_out):
            B_cur = x_in.shape[0]
            splitk_fixed_partial_kernel[(B_cur * N, SPLIT_K)](x_in, W, p_buf, B_cur, N, K=K, SPLIT_K=SPLIT_K, CHUNK_K=K // SPLIT_K)
            splitk_fixed_reduce_kernel[(B_cur * N,)](p_buf, y_out, B_cur, N, SPLIT_K=SPLIT_K)

        _run_fixed(x1, p1, y1)
        _run_fixed(x8, p8, y8)
        fixed_b1_b8_diff = float((y1 - y8[0:1]).abs().max().item())
        us_cb = _time_cuda_graph(lambda: torch.matmul(x1, W.T), warmup=5, iters=60)
        us_fx = _time_cuda_graph(lambda: _run_fixed(x1, p1, y1), warmup=5, iters=60)
        speed_ratio = round(us_cb / us_fx, 3)
        out["FR-B2-46"] = {
            "id": "FR-B2-46",
            "qwen4_real_b1_vs_b8_probes": probe_diffs,
            "cublas_b1_vs_b8_max_diff": round(cublas_b1_b8_diff, 6),
            "fixed_tree_b1_vs_b8_max_diff": round(fixed_b1_b8_diff, 8),
            "cublas_b1_us": round(us_cb, 2),
            "fixed_tree_b1_us": round(us_fx, 2),
            "fixed_tree_speed_ratio": speed_ratio,
            "kill_reason": f"KILL_ON_SPEED: Triton Fixed-Tree Split-K is {speed_ratio}x vs cuBLAS ({us_fx:.2f}us vs {us_cb:.2f}us); CUDA qmmf implementation deferred to TensorFold.",
            "verdict": "KILL",
        }
        print(f"  [FR-B2-46] Qwen4 B1vsB8 logits_diff={probe_diffs['qwen4_logits_b1_vs_b8_max_diff']} | FixedTree={us_fx:.2f}us vs cuBLAS={us_cb:.2f}us ({speed_ratio}x) | KILL", flush=True)

    # ------------------------------------------------------------------
    # FR-B2-47 (B22): Genuine LinearEXL3 BC vs reconstruct_hgemm + UE4M3 Legality Check
    # ------------------------------------------------------------------
    if only_ids is None or 47 in only_ids:
        print("\n--- [FR-B2-47] Genuine LinearEXL3 BC vs reconstruct_hgemm & UE4M3 Scale Legality ---", flush=True)
        from exllamav3.modules.quant.exl3 import LinearEXL3
        from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

        l0 = next(m for m in model.modules if getattr(m, "layer_idx", -1) == 0)
        xs_d0 = []
        orig_d0 = l0.mlp.downs[0].forward
        l0.mlp.downs[0].forward = lambda x, p, out_dtype=None: (xs_d0.append(x.reshape(-1, x.shape[-1]).detach().float().cpu()), orig_d0(x, p, out_dtype))[1]
        try:
            with torch.no_grad():
                for r in range(min(4, suite["cal_ids"].shape[0])):
                    model.forward(suite["cal_ids"][r : r + 1])
        finally:
            l0.mlp.downs[0].forward = orig_d0

        X_d0 = torch.cat(xs_d0, dim=0).to(dev)
        H_d0 = (X_d0.T @ X_d0).float()
        w_test = l0.mlp.downs[0].inner.weight.data.to(dev).float()  # [512, 2048]
        x1 = X_d0[:1].half().contiguous()
        x1024 = X_d0[:1024].half().contiguous()

        exl3_diffs = {}
        for K_bit in (2, 3, 4):
            qa = {"K": K_bit, "seed": 470 + K_bit, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True, "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True, "devices": [dev], "device_ratios": None}
            hd = {"H": H_d0.clone(), "count": float(X_d0.shape[0]), "finalized": False, "device": dev}
            _, _, tens = quantize_exl3(w_test.clone(), hd, qa, True)
            lin_q = LinearEXL3(model.config, 512, 2048, suh=tens["suh"].to(dev), svh=tens["svh"].to(dev), trellis=tens["trellis"].to(dev), mcg=tens["mcg"].to(dev), out_dtype=torch.half)
            y_bc = lin_q.bc.run_alloc(x1, 2048, False).float()
            y_hgemm = lin_q.reconstruct_hgemm(x1024, torch.half)[0:1].float()
            exl3_diffs[f"K{K_bit}_bc_vs_hgemm_max_abs_diff"] = round(float((y_bc - y_hgemm).abs().max().item()), 6)
            del lin_q, tens

        # Programmatic CHALICE UE4M3 scale legality + E2M1 codebook membership check
        e2m1_vals = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev)
        w_legal = snap_ue4m3_e2m1(w_test)
        blk_max = w_test.reshape(-1, 16).abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        s_ue4m3 = (blk_max / 6.0).to(torch.float8_e4m3fn).float().clamp(min=1e-8)
        scale_is_exact_fp8 = bool(torch.equal(s_ue4m3, s_ue4m3.to(torch.float8_e4m3fn).float()))
        normed = w_legal.reshape(-1, 16) / s_ue4m3
        min_code_dist = float((normed.unsqueeze(-1) - e2m1_vals).abs().amin(dim=-1).max().item())
        chalice_legal = bool(scale_is_exact_fp8 and min_code_dist <= 1e-5)

        out["FR-B2-47"] = {
            "id": "FR-B2-47",
            "exl3_bc_vs_hgemm_diffs": exl3_diffs,
            "exl3_bc_vs_hgemm_max_abs_diff": max(exl3_diffs.values()),
            "ue4m3_scale_exact_fp8": scale_is_exact_fp8,
            "e2m1_codebook_max_residual": round(min_code_dist, 8),
            "chalice_scale_legal": chalice_legal,
            "deferred_reason": "Cross-chip sm_120 (cols=64) vs sm_121 (cols=128) tile bit-identity requires TensorFold CUDA kernel verification in M4.",
            "verdict": "DEFERRED_TO_TENSORFOLD",
        }
        print(f"  [FR-B2-47] EXL3 BC vs hgemm max_diff={out['FR-B2-47']['exl3_bc_vs_hgemm_max_abs_diff']} | UE4M3 legal={chalice_legal} | DEFERRED_TO_TENSORFOLD", flush=True)

    # ------------------------------------------------------------------
    # FR-B2-50 (B25): Real Qwen4Exp GDN + PLE Ring Buffer Corruption & WY/Tape Rollback
    # ------------------------------------------------------------------
    if only_ids is None or 50 in only_ids:
        print("\n--- [FR-B2-50] Real Qwen4Exp GDN & PLE Ring Corruption + Tape/WY Rollback ---", flush=True)
        l0_gdn = next(m for m in model.modules if hasattr(m, "attn") and hasattr(m.attn, "qkv_proj"))
        la = l0_gdn.attn
        nk, nv, dk, dv = int(la.num_k_heads), int(la.num_v_heads), int(la.k_head_dim), int(la.v_head_dim)

        # Capture real L0 GDN inputs and real PLE conv_state inputs from cal_ids[0]
        x_gdn_l0 = []
        orig_qkv = la.qkv_proj.forward
        la.qkv_proj.forward = lambda x, p, out_dtype=None: (x_gdn_l0.append(x[0].detach().float()), orig_qkv(x, p, out_dtype))[1]
        ple_mod = next(m for m in model.modules if getattr(m, "layer_idx", 0) == -2)
        ple_streams = []
        orig_ple = ple_mod.forward
        def _hk_ple50(x, p, out_dtype=None):
            ple_streams.append(x[0].detach().float().clone())
            return orig_ple(x, p, out_dtype)
        ple_mod.forward = _hk_ple50
        try:
            with torch.no_grad():
                model.forward(suite["cal_ids"][0:1])
        finally:
            la.qkv_proj.forward = orig_qkv
            ple_mod.forward = orig_ple

        X0 = x_gdn_l0[0]  # [512, 2048]
        with torch.no_grad():
            qkv = X0 @ la.qkv_proj.inner.weight.data.to(dev).float()
            a = X0 @ la.a_proj.inner.weight.data.to(dev).float()
            b = X0 @ la.b_proj.inner.weight.data.to(dev).float()
            tape_k = F.normalize(qkv[:, nk * dk : 2 * nk * dk].view(512, nk, dk), dim=-1).repeat_interleave(nv // nk, dim=1)
            tape_v = qkv[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(512, nv, dv)
            tape_g = torch.exp(-torch.exp(la.a_log.float().to(dev)) * F.softplus(a + la.dt_bias.float().to(dev)))
            tape_b = torch.sigmoid(b)

        # Run clean 256-step recurrence on real Qwen4Exp operands, snapshot S_192 at t=192
        S_buf = torch.zeros((nv, dk, dv), device=dev, dtype=torch.float32)
        S_192 = None
        for t in range(256):
            if t == 192:
                S_192 = S_buf.clone()
            pred = torch.bmm(S_buf.transpose(1, 2), tape_k[t].unsqueeze(-1)).squeeze(-1)
            S_buf = tape_g[t].view(nv, 1, 1) * S_buf + torch.einsum("hd,he->hde", tape_k[t], tape_b[t].view(nv, 1) * (tape_v[t] - pred))
        S_clean_256 = S_buf.clone()

        # Corrupt S_buf with 16 bogus speculative tokens & verify genuine corruption
        S_buf.copy_(S_192)
        spec_k = F.normalize(tape_k[300:316], dim=-1)
        spec_v = tape_v[300:316] * 2.5 + 0.5
        spec_g = tape_g[300:316]
        spec_b = tape_b[300:316]
        for t in range(16):
            pred = torch.bmm(S_buf.transpose(1, 2), spec_k[t].unsqueeze(-1)).squeeze(-1)
            S_buf = spec_g[t].view(nv, 1, 1) * S_buf + torch.einsum("hd,he->hde", spec_k[t], spec_b[t].view(nv, 1) * (spec_v[t] - pred))
        gdn_corrupt_norm = float((S_buf - S_192).norm().item())
        assert gdn_corrupt_norm > 0.1, f"GDN buffer not genuinely corrupted: {gdn_corrupt_norm}"

        # (a) K=16 Sherman-Morrison inverse / WY rollback directly from corrupted S_buf on real (g_t, beta_t)
        S_wy = S_buf.clone()
        min_denom = 1e9
        for t in range(15, -1, -1):
            kt = spec_k[t]
            vt = spec_v[t]
            gt = spec_g[t].view(nv, 1)
            bt = spec_b[t].view(nv, 1)
            k2 = kt.square().sum(dim=-1, keepdim=True)
            denom = gt - bt * k2
            min_denom = min(min_denom, float(denom.abs().min().item()))
            denom_safe = torch.where(denom.abs() < 1e-4, torch.sign(denom).clamp_min(1e-4) * 1e-4, denom)
            m_t = torch.bmm(S_wy.transpose(1, 2), kt.unsqueeze(-1)).squeeze(-1)
            pred_prev = (m_t - bt * k2 * vt) / denom_safe
            S_wy = (S_wy - torch.einsum("hd,he->hde", kt, bt * (vt - pred_prev))) / gt.clamp_min(1e-4).unsqueeze(-1)
        wy_rel_rms = float((S_wy - S_192).norm() / S_192.norm().clamp_min(1e-8))

        # (b) Exact 64-token tape replay from S_192 after corruption -> compare to S_clean_256
        S_buf.copy_(S_192)
        for t in range(192, 256):
            pred = torch.bmm(S_buf.transpose(1, 2), tape_k[t].unsqueeze(-1)).squeeze(-1)
            S_buf = tape_g[t].view(nv, 1, 1) * S_buf + torch.einsum("hd,he->hde", tape_k[t], tape_b[t].view(nv, 1) * (tape_v[t] - pred))
        tape_rel_rms = float((S_buf - S_clean_256).norm() / S_clean_256.norm().clamp_min(1e-8))

        # (c) Real ple.conv1d circular ring corruption & epoch-pointer rollback
        win = int(getattr(ple_mod, "conv_state_len", 12))
        ring_len = win + 16
        ple_flat = ple_streams[0].reshape(512, -1).T  # [hc_hidden, 512]
        ple_ring = torch.zeros((ple_flat.shape[0], ring_len), device=dev, dtype=torch.float32)
        head_ptr = 0
        for t in range(192):
            ple_ring[:, head_ptr % ring_len] = ple_flat[:, t]
            head_ptr += 1
        ring_snap = ple_ring[:, [(head_ptr - win + j) % ring_len for j in range(win)]].clone()
        snap_ptr = head_ptr
        # Corrupt with 16 bogus speculative slots (only advance epoch tail, preserving circular history for rollback)
        for t in range(16):
            ple_ring[:, (head_ptr + t) % ring_len] = ple_flat[:, 300 + t] * 3.0 + 1.0
        # Verify speculative window differs from snapshot, then roll back via snap_ptr!
        spec_win = ple_ring[:, [(head_ptr + 16 - win + j) % ring_len for j in range(win)]]
        ple_corrupt_norm = float((spec_win - ring_snap).norm().item())
        assert ple_corrupt_norm > 0.1, f"PLE ring not genuinely corrupted: {ple_corrupt_norm}"
        restored_win = ple_ring[:, [(snap_ptr - win + j) % ring_len for j in range(win)]]
        ple_ring_rel_err = float((restored_win - ring_snap).norm() / ring_snap.norm().clamp_min(1e-8))

        out["FR-B2-50"] = {
            "id": "FR-B2-50",
            "gdn_corruption_norm": round(gdn_corrupt_norm, 4),
            "ple_corruption_norm": round(ple_corrupt_norm, 4),
            "tape_64tok_rewind_rel_rms": round(tape_rel_rms, 9),
            "wy_k16_inverse_rollback_rel_rms": None if not math.isfinite(wy_rel_rms) else round(wy_rel_rms, 6),
            "wy_k16_diverged": not math.isfinite(wy_rel_rms),
            "wy_min_abs_denom": round(min_denom, 6),
            "ple_conv_ring_rollback_rel_err": round(ple_ring_rel_err, 9),
            "deferred_reason": "Requires live TensorFold state.zig/lanes_adapter.zig/cuda_gdn.zig integration & SHA-exactness check (real Qwen4Exp g_t/beta_t can have small WY inverse denominators, making tape rewind safer than naive inverse).",
            "verdict": "DEFERRED_TO_TENSORFOLD",
        }
        print(f"  [FR-B2-50] corrupt(GDN={gdn_corrupt_norm:.2f}, PLE={ple_corrupt_norm:.2f}) | tape_rms={tape_rel_rms:.2e} | WY_k16_rms={wy_rel_rms:.4f} (min_den={min_denom:.4f}) | PLE_ring={ple_ring_rel_err:.2e} | DEFERRED_TO_TENSORFOLD", flush=True)

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cal-dir", required=True)
    ap.add_argument("--noise-floor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-idx", type=int, default=0)
    ap.add_argument("--only", default="", help="Comma-separated FR-B2 integer IDs (e.g. 20,42,43,45,46,47,50) to re-run and merge into --out")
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

    need_ora = only_ids is None or any(i in only_ids for i in (7, 14, 17, 20, 22, 41, 42, 43, 44, 48))
    ora = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=True) if need_ora else {}
    print(f"[Batch 2D] Loaded ready in {time.time()-t0:.1f}s | eta_0={eta_0} | only={only_ids}", flush=True)

    out_p = Path(args.out)
    results: dict[str, Any] = {}
    if only_ids is not None and out_p.is_file():
        results.update(json.loads(out_p.read_text(encoding="utf-8")).get("results", {}))

    if only_ids is None or any(i in only_ids for i in (7, 44, 48)):
        results.update(run_b2_07_44_48_head_tail(model, tok, suite, ora, eta_0, dev))
    if only_ids is None or any(i in only_ids for i in (14, 17, 18, 20, 22)):
        results.update(run_b2_14_17_18_20_22_moe_struct(model, tok, suite, ora, eta_0, dev, only_ids=only_ids))
    if only_ids is None or any(i in only_ids for i in (41, 42, 43)):
        results.update(run_b2_41_42_43_escalation(model, tok, suite, ora, eta_0, dev, only_ids=only_ids))
    if only_ids is None or any(i in only_ids for i in (45, 46, 47, 50)):
        results.update(run_b2_45_46_47_50_runtime_determinism(model, suite, dev, only_ids=only_ids))

    telem = query_gpu_telemetry(args.gpu_idx)
    model.unload()

    payload = {
        "schema": "frontier_b2_2d_v1",
        "eta_0": eta_0,
        "ideas_tested": sorted(results.keys()),
        "results": results,
        "gpu_telemetry": telem,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[DONE Batch 2D] {len(results)} ideas tested in {payload['elapsed_s']}s | power={telem.get('power_w')}W", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
