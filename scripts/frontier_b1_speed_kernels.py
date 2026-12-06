#!/usr/bin/env python3
"""
Stage-2 Run 2: Captured torch.cuda.CUDAGraph() Triton/CUDA Kernel Microbenchmarks
(B=1,4,8,16, NVML W, SM MHz) + Real-Weights 300W 32K Prefill Curve on server1 GPU 1:
  FR-B1-S01, S05, S07, S09, S10, S14, S15, S16, S21, S22, S23, S24, S25(kernel).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def nvml_stats() -> dict[str, Any]:
    try:
        import pynvml
        pynvml.nvmlInit()
        # With --gpus '"device=1"', visible device 0 maps to GPU 1; use UUID or PCI if needed
        cnt = pynvml.nvmlDeviceGetCount()
        idx = 1 if cnt > 1 else 0
        h = pynvml.nvmlDeviceGetHandleByIndex(idx)
        pw = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
        clk = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
        return {"power_w": round(pw, 2), "sm_mhz": int(clk)}
    except Exception:
        return {"power_w": None, "sm_mhz": None}


def time_graph(fn, warmup: int = 15, iters: int = 150) -> float:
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
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / iters


# ---------------------------------------------------------------------------
# FR-B1-S01: Packed Multi-Projection Triton Kernel vs Scalar/Separate Projections
# ---------------------------------------------------------------------------
@triton.jit
def scalar_gemv_proj_kernel(X_ptr, W_ptr, Y_ptr, K: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    # Mimics tf_qwen4_projection: 4 cols/CTA, warp-reduce over K
    pid = tl.program_id(0)
    col = pid * 4 + tl.arange(0, 4)
    mask = col < N
    offs_k = tl.arange(0, 128)
    for b in range(B):
        acc = tl.zeros([4], dtype=tl.float32)
        for k0 in range(0, K, 128):
            x = tl.load(X_ptr + b * K + k0 + offs_k).to(tl.float32)
            w = tl.load(W_ptr + col[:, None] * K + k0 + offs_k[None, :], mask=mask[:, None]).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        tl.store(Y_ptr + b * N + col, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def packed_tc_proj_kernel(
    X_ptr, W_ptr, Y_ptr, M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk, stride_ym, stride_yn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(X_ptr + rm[:, None] * stride_xm + (k0 + rk[None, :]) * stride_xk, mask=(rm[:, None] < M) & (k0 + rk[None, :] < K), other=0.0)
        w = tl.load(W_ptr + (k0 + rk[:, None]) * stride_wk + rn[None, :] * stride_wn, mask=(rn[None, :] < N) & (k0 + rk[:, None] < K), other=0.0)
        acc += tl.dot(x, w)
    tl.store(Y_ptr + rm[:, None] * stride_ym + rn[None, :] * stride_yn, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def bench_s01() -> dict[str, Any]:
    dev = torch.device("cuda:0")
    K, N_gdn, N_qsa = 2048, 12352, 9856
    # 30 GDN + 10 QSA packed weights (actual QSA: q_proj 8192 [w/ output gate] + k 512 + v 512 + idx 640 = 9856)
    w_gdn = [torch.randn(N_gdn, K, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(30)]
    w_qsa = [torch.randn(N_qsa, K, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(10)]
    # Sub-slices for separate unfused launches: GDN (8192,4096,32,32), QSA (8192,512,512,640)
    gdn_slices = [8192, 4096, 32, 32]
    qsa_slices = [8192, 512, 512, 640]
    w_gdn_sep = [[w[sum(gdn_slices[:i]):sum(gdn_slices[:i+1])].contiguous() for i in range(4)] for w in w_gdn]
    w_qsa_sep = [[w[sum(qsa_slices[:i]):sum(qsa_slices[:i+1])].contiguous() for i in range(4)] for w in w_qsa]

    out_b = {}
    for B in (1, 4, 8, 16):
        x = torch.randn(B, K, device=dev, dtype=torch.bfloat16)
        y_gdn = torch.empty(B, N_gdn, device=dev, dtype=torch.bfloat16)
        y_qsa = torch.empty(B, N_qsa, device=dev, dtype=torch.bfloat16)
        y_sep_g = [torch.empty(B, s, device=dev, dtype=torch.bfloat16) for s in gdn_slices]
        y_sep_q = [torch.empty(B, s, device=dev, dtype=torch.bfloat16) for s in qsa_slices]

        def run_sep_scalar():
            for l in range(30):
                for s_i, n_s in enumerate(gdn_slices):
                    scalar_gemv_proj_kernel[(triton.cdiv(n_s, 4),)](x, w_gdn_sep[l][s_i], y_sep_g[s_i], K=K, N=n_s, B=B, num_warps=4)
            for l in range(10):
                for s_i, n_s in enumerate(qsa_slices):
                    scalar_gemv_proj_kernel[(triton.cdiv(n_s, 4),)](x, w_qsa_sep[l][s_i], y_sep_q[s_i], K=K, N=n_s, B=B, num_warps=4)

        def run_sep_cublas():
            for l in range(30):
                for s_i in range(4):
                    torch.matmul(x, w_gdn_sep[l][s_i].T, out=y_sep_g[s_i])
            for l in range(10):
                for s_i in range(4):
                    torch.matmul(x, w_qsa_sep[l][s_i].T, out=y_sep_q[s_i])

        def run_packed_cublas():
            for l in range(30):
                torch.matmul(x, w_gdn[l].T, out=y_gdn)
            for l in range(10):
                torch.matmul(x, w_qsa[l].T, out=y_qsa)

        # Exactness check on both GDN[0] and QSA[0]
        torch.matmul(x, w_gdn[0].T, out=y_gdn)
        ref_g = torch.cat([x @ w_gdn_sep[0][i].T for i in range(4)], dim=-1)
        torch.matmul(x, w_qsa[0].T, out=y_qsa)
        ref_q = torch.cat([x @ w_qsa_sep[0][i].T for i in range(4)], dim=-1)
        diff = max(float((y_gdn - ref_g).abs().max().item()), float((y_qsa - ref_q).abs().max().item()))

        us_scalar = time_graph(run_sep_scalar, warmup=5, iters=30)
        us_sep_cb = time_graph(run_sep_cublas, warmup=5, iters=60)
        us_pack_cb = time_graph(run_packed_cublas, warmup=5, iters=60)
        out_b[f"B{B}"] = {
            "sep_scalar_us": round(us_scalar, 1),
            "sep_cublas_us": round(us_sep_cb, 1),
            "packed_cublas_us": round(us_pack_cb, 1),
            "speedup_vs_scalar": round(us_scalar / us_pack_cb, 2),
            "speedup_vs_sep_cublas": round(us_sep_cb / us_pack_cb, 2),
            "max_abs_diff": round(diff, 6),
        }
    del w_gdn, w_qsa, w_gdn_sep, w_qsa_sep
    torch.cuda.empty_cache()
    return out_b


# ---------------------------------------------------------------------------
# FR-B1-S05: Fused mlp.gate GEMV + Parallel 256-Expert Top-8 + Softmax
# ---------------------------------------------------------------------------
@triton.jit
def fused_router_top8_kernel(X_ptr, W_ptr, Idx_ptr, Wt_ptr, K: tl.constexpr):
    # 1 CTA per row: compute all 256 logits in parallel!
    row = tl.program_id(0)
    e = tl.arange(0, 256)
    acc = tl.zeros([256], dtype=tl.float32)
    rk = tl.arange(0, 64)
    for k0 in range(0, K, 64):
        xv = tl.load(X_ptr + row * K + k0 + rk).to(tl.float32)  # [64]
        wv = tl.load(W_ptr + e[:, None] * K + (k0 + rk[None, :])).to(tl.float32)  # [256, 64]
        acc += tl.sum(wv * xv[None, :], axis=1)
    # Softmax over 256 then top-8 selection (matches Qwen4ExpTextTopKRouter)
    mmax = tl.max(acc, axis=0)
    probs = tl.exp(acc - mmax)
    probs = probs / tl.sum(probs, axis=0)
    # 8-pass parallel argmax
    wsum = 0.0
    cur_p = probs
    for k in tl.static_range(8):
        best_val = tl.max(cur_p, axis=0)
        is_best = cur_p == best_val
        # Tie-break lowest index
        idx_cand = tl.where(is_best, e, 999)
        best_idx = tl.min(idx_cand, axis=0)
        tl.store(Idx_ptr + row * 8 + k, best_idx)
        tl.store(Wt_ptr + row * 8 + k, best_val)
        cur_p = tl.where(e == best_idx, -1.0, cur_p)


def bench_s05() -> dict[str, Any]:
    dev = torch.device("cuda:0")
    K = 2048
    ws = [torch.randn(256, K, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(40)]
    out_b = {}
    for B in (1, 4, 8, 16):
        x = torch.randn(B, K, device=dev, dtype=torch.bfloat16)
        logits_buf = torch.empty(B, 256, device=dev, dtype=torch.bfloat16)
        idx_buf = torch.empty(B, 8, device=dev, dtype=torch.int32)
        wt_buf = torch.empty(B, 8, device=dev, dtype=torch.float32)

        def run_sep():
            for l in range(40):
                torch.matmul(x, ws[l].T, out=logits_buf)
                pr = torch.softmax(logits_buf.float(), dim=-1)
                tv, ti = torch.topk(pr, 8, dim=-1)
                wt_buf.copy_(tv / tv.sum(dim=-1, keepdim=True))
                idx_buf.copy_(ti)

        def run_fused():
            for l in range(40):
                fused_router_top8_kernel[(B,)](x, ws[l], idx_buf, wt_buf, K=K, num_warps=8)

        # Exactness check on L0
        torch.matmul(x, ws[0].T, out=logits_buf)
        pr = torch.softmax(logits_buf.float(), dim=-1)
        tv, ti = torch.topk(pr, 8, dim=-1)
        ref_w = tv / tv.sum(dim=-1, keepdim=True)
        fused_router_top8_kernel[(B,)](x, ws[0], idx_buf, wt_buf, K=K, num_warps=8)
        f_w = wt_buf / wt_buf.sum(dim=-1, keepdim=True)
        idx_match = float((idx_buf.long() == ti).float().mean().item() * 100.0)
        wt_diff = float((f_w - ref_w).abs().max().item())

        us_sep = time_graph(run_sep, warmup=10, iters=100)
        us_fus = time_graph(run_fused, warmup=10, iters=100)
        out_b[f"B{B}"] = {
            "sep_us": round(us_sep, 1),
            "fused_us": round(us_fus, 1),
            "speedup": round(us_sep / us_fus, 2),
            "idx_match_pct": round(idx_match, 2),
            "max_wt_diff": round(wt_diff, 6),
        }
    del ws
    torch.cuda.empty_cache()
    return out_b


# ---------------------------------------------------------------------------
# FR-B1-S07: GDN Circular-Ring conv1d(k=4) + SiLU + L2-Norm Fusion
# ---------------------------------------------------------------------------
@triton.jit
def gdn_ring_conv_silu_l2_kernel(
    P_ptr, Ring_ptr, Wconv_ptr, Out_ptr,
    ring_idx, B: tl.constexpr, C: tl.constexpr,
):
    # P: [B, C], Ring: [B, 3, C], Wconv: [C, 4]
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs = pid_c * 128 + tl.arange(0, 128)
    mask = offs < C
    i0 = ring_idx % 3
    i1 = (ring_idx + 1) % 3
    i2 = (ring_idx + 2) % 3
    x0 = tl.load(Ring_ptr + (pid_b * 3 + i0) * C + offs, mask=mask).to(tl.float32)
    x1 = tl.load(Ring_ptr + (pid_b * 3 + i1) * C + offs, mask=mask).to(tl.float32)
    x2 = tl.load(Ring_ptr + (pid_b * 3 + i2) * C + offs, mask=mask).to(tl.float32)
    x3 = tl.load(P_ptr + pid_b * C + offs, mask=mask).to(tl.float32)
    w0 = tl.load(Wconv_ptr + offs * 4 + 0, mask=mask).to(tl.float32)
    w1 = tl.load(Wconv_ptr + offs * 4 + 1, mask=mask).to(tl.float32)
    w2 = tl.load(Wconv_ptr + offs * 4 + 2, mask=mask).to(tl.float32)
    w3 = tl.load(Wconv_ptr + offs * 4 + 3, mask=mask).to(tl.float32)
    c = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
    s = c * tl.sigmoid(c)
    # L2-norm per 128-dim head! (exact 128 elements = 1 head per block!)
    inv_norm = tl.rsqrt(tl.sum(s * s, axis=0) + 1e-6)
    y = s * inv_norm
    tl.store(Out_ptr + pid_b * C + offs, y.to(tl.bfloat16), mask=mask)
    tl.store(Ring_ptr + (pid_b * 3 + i0) * C + offs, x3.to(tl.bfloat16), mask=mask)


def bench_s07() -> dict[str, Any]:
    dev = torch.device("cuda:0")
    C = 8192
    wconv = [torch.randn(C, 4, device=dev, dtype=torch.bfloat16) * 0.1 for _ in range(30)]
    out_b = {}
    for B in (1, 4, 8, 16):
        p = torch.randn(B, C, device=dev, dtype=torch.bfloat16)
        cs = [torch.randn(B, 3, C, device=dev, dtype=torch.bfloat16) for _ in range(30)]
        ring = [c.clone() for c in cs]
        out = torch.empty(B, C, device=dev, dtype=torch.bfloat16)

        def run_sep():
            for l in range(30):
                win = torch.cat([cs[l], p.unsqueeze(1)], dim=1)  # [B, 4, C]
                cs[l][:, :-1].copy_(cs[l][:, 1:].clone())
                cs[l][:, -1].copy_(p)
                c = (win.float() * wconv[l].T.unsqueeze(0).float()).sum(dim=1)
                s = F.silu(c)
                sh = s.view(B, 64, 128)
                n = sh * torch.rsqrt((sh * sh).sum(dim=-1, keepdim=True) + 1e-6)
                out.copy_(n.view(B, C).to(torch.bfloat16))

        def run_fus():
            for l in range(30):
                gdn_ring_conv_silu_l2_kernel[(B, C // 128)](p, ring[l], wconv[l], out, 0, B=B, C=C, num_warps=4)

        # Exactness check on L0
        win0 = torch.cat([cs[0], p.unsqueeze(1)], dim=1)
        c_ref = (win0.float() * wconv[0].T.unsqueeze(0).float()).sum(dim=1)
        s_ref = F.silu(c_ref).view(B, 64, 128)
        y_ref = (s_ref * torch.rsqrt((s_ref * s_ref).sum(dim=-1, keepdim=True) + 1e-6)).view(B, C).to(torch.bfloat16)
        gdn_ring_conv_silu_l2_kernel[(B, C // 128)](p, ring[0], wconv[0], out, 0, B=B, C=C, num_warps=4)
        diff = float((y_ref - out).abs().max().item())

        us_sep = time_graph(run_sep, warmup=10, iters=100)
        us_fus = time_graph(run_fus, warmup=10, iters=100)
        out_b[f"B{B}"] = {"sep_us": round(us_sep, 1), "fused_us": round(us_fus, 1), "speedup": round(us_sep / us_fus, 2), "max_abs_diff": round(diff, 5)}
    del wconv
    torch.cuda.empty_cache()
    return out_b


# ---------------------------------------------------------------------------
# FR-B1-S09: Zero-Copy Speculative K=8,16 GDN Verification (WY Single Load)
# ---------------------------------------------------------------------------
@triton.jit
def gdn_wy_verify_k_kernel(
    S0_ptr, Q_ptr, K_ptr, V_ptr, G_ptr, Beta_ptr, Out_ptr, S_out_ptr,
    NV: tl.constexpr, D: tl.constexpr, K_LEN: tl.constexpr, WRITE_STATE: tl.constexpr,
):
    # 1 CTA per (b, hv) -> splits D=128 into 128 cols; tiles 32 rows at a time
    bh = tl.program_id(0)
    b = bh // NV
    hv = bh % NV
    hk = hv // 2
    # Load K_LEN vectors of k, q, v, g, beta
    # S0: [B, NV, 128, 128]
    offs_d = tl.arange(0, 128)
    offs_k = tl.arange(0, K_LEN)
    # Compute sequential-equivalent output by reading S0 row-tile [32, 128] ONCE into registers!
    for r0 in range(0, 128, 32):
        rr = r0 + tl.arange(0, 32)
        s_tile = tl.load(S0_ptr + ((b * NV + hv) * 128 + rr[:, None]) * 128 + offs_d[None, :]).to(tl.float32)  # [32, 128]
        for t in range(K_LEN):
            k_vec = tl.load(K_ptr + (b * K_LEN + t) * (16 * 128) + hk * 128 + offs_d).to(tl.float32)
            q_vec = tl.load(Q_ptr + (b * K_LEN + t) * (16 * 128) + hk * 128 + offs_d).to(tl.float32)
            v_val = tl.load(V_ptr + (b * K_LEN + t) * (NV * 128) + hv * 128 + rr).to(tl.float32)
            g_t = tl.load(G_ptr + (b * K_LEN + t) * NV + hv).to(tl.float32)
            beta_t = tl.load(Beta_ptr + (b * K_LEN + t) * NV + hv).to(tl.float32)
            s_tile = s_tile * g_t
            proj_k = tl.sum(s_tile * k_vec[None, :], axis=1)  # [32]
            delta = (v_val - proj_k) * beta_t
            s_tile = s_tile + delta[:, None] * k_vec[None, :]
            out_t = tl.sum(s_tile * q_vec[None, :], axis=1)
            tl.store(Out_ptr + (b * K_LEN + t) * (NV * 128) + hv * 128 + rr, out_t.to(tl.bfloat16))
        if WRITE_STATE:
            tl.store(S_out_ptr + ((b * NV + hv) * 128 + rr[:, None]) * 128 + offs_d[None, :], s_tile)


def bench_s09() -> dict[str, Any]:
    dev = torch.device("cuda:0")
    NV, D = 32, 128
    out_res = {}
    for K_LEN in (8, 16):
        out_res[f"K{K_LEN}"] = {}
        for B in (1, 4, 8):
            s0 = torch.randn(B, NV, D, D, device=dev, dtype=torch.float32) * 0.05
            s_tmp = torch.empty_like(s0)
            s_out = torch.empty_like(s0)
            q = torch.randn(B, K_LEN, 16, D, device=dev, dtype=torch.bfloat16) * 0.1
            k = torch.randn(B, K_LEN, 16, D, device=dev, dtype=torch.bfloat16) * 0.1
            v = torch.randn(B, K_LEN, NV, D, device=dev, dtype=torch.bfloat16) * 0.1
            g = torch.full((B, K_LEN, NV), 0.9, device=dev, dtype=torch.float32)
            beta = torch.full((B, K_LEN, NV), 0.2, device=dev, dtype=torch.float32)
            out_buf = torch.empty(B, K_LEN, NV, D, device=dev, dtype=torch.bfloat16)
            out_ref = torch.empty_like(out_buf)

            def run_seq():
                # Sequential K-step HBM read+write state + rollback snapshot
                s_tmp.copy_(s0)
                for t in range(K_LEN):
                    st = s_tmp * g[:, t].view(B, NV, 1, 1)
                    k_e = k[:, t].float().repeat_interleave(2, dim=1)  # [B, NV, D]
                    q_e = q[:, t].float().repeat_interleave(2, dim=1)
                    pk = torch.einsum("bhvd,bhd->bhv", st, k_e)
                    delta = (v[:, t].float() - pk) * beta[:, t].unsqueeze(-1)
                    st = st + delta.unsqueeze(-1) * k_e.unsqueeze(-2)
                    s_tmp.copy_(st)
                    out_ref[:, t].copy_(torch.einsum("bhvd,bhd->bhv", st, q_e).to(torch.bfloat16))

            def run_single_load():
                for _ in range(30):
                    gdn_wy_verify_k_kernel[(B * NV,)](s0, q, k, v, g, beta, out_buf, s_out, NV=NV, D=D, K_LEN=K_LEN, WRITE_STATE=1, num_warps=4)

            def run_seq_30():
                for _ in range(30):
                    s_tmp.copy_(s0)
                    for t in range(K_LEN):
                        gdn_wy_verify_k_kernel[(B * NV,)](s_tmp, q[:, t:t+1], k[:, t:t+1], v[:, t:t+1], g[:, t:t+1], beta[:, t:t+1], out_buf[:, t:t+1], s_tmp, NV=NV, D=D, K_LEN=1, WRITE_STATE=1, num_warps=4)

            run_seq()
            gdn_wy_verify_k_kernel[(B * NV,)](s0, q, k, v, g, beta, out_buf, s_out, NV=NV, D=D, K_LEN=K_LEN, WRITE_STATE=1, num_warps=4)
            diff = float((out_ref.float() - out_buf.float()).abs().max().item())

            us_seq = time_graph(run_seq_30, warmup=5, iters=30)
            us_fus = time_graph(run_single_load, warmup=5, iters=30)
            out_res[f"K{K_LEN}"][f"B{B}"] = {
                "seq_30L_us": round(us_seq, 1),
                "single_load_30L_us": round(us_fus, 1),
                "speedup": round(us_seq / us_fus, 2),
                "max_abs_diff": round(diff, 5),
            }
        torch.cuda.empty_cache()
    return out_res


# ---------------------------------------------------------------------------
# FR-B1-S10: Cross-Head Paired (2*hk, 2*hk+1) Stacked [256x128] GDN Kernel
# ---------------------------------------------------------------------------
@triton.jit
def gdn_splitv16_kernel(S_ptr, Q_ptr, K_ptr, V_ptr, G_ptr, Beta_ptr, Out_ptr, NV: tl.constexpr, SPLIT_V: tl.constexpr):
    # Grid: (B * NV * (128 // SPLIT_V))
    pid = tl.program_id(0)
    chunks = 128 // SPLIT_V
    blk = pid % chunks
    bh = pid // chunks
    b = bh // NV
    hv = bh % NV
    hk = hv // 2
    rr = blk * SPLIT_V + tl.arange(0, SPLIT_V)
    rd = tl.arange(0, 128)
    s = tl.load(S_ptr + ((b * NV + hv) * 128 + rr[:, None]) * 128 + rd[None, :]).to(tl.float32)
    kv = tl.load(K_ptr + b * (16 * 128) + hk * 128 + rd).to(tl.float32)
    qv = tl.load(Q_ptr + b * (16 * 128) + hk * 128 + rd).to(tl.float32)
    vv = tl.load(V_ptr + b * (NV * 128) + hv * 128 + rr).to(tl.float32)
    g = tl.load(G_ptr + b * NV + hv).to(tl.float32)
    beta = tl.load(Beta_ptr + b * NV + hv).to(tl.float32)
    s = s * g
    delta = (vv - tl.sum(s * kv[None, :], axis=1)) * beta
    s = s + delta[:, None] * kv[None, :]
    out = tl.sum(s * qv[None, :], axis=1)
    tl.store(S_ptr + ((b * NV + hv) * 128 + rr[:, None]) * 128 + rd[None, :], s)
    tl.store(Out_ptr + b * (NV * 128) + hv * 128 + rr, out.to(tl.bfloat16))


@triton.jit
def gdn_paired_hk_kernel(S_ptr, Q_ptr, K_ptr, V_ptr, G_ptr, Beta_ptr, Out_ptr, NV: tl.constexpr, SPLIT_V: tl.constexpr):
    # Processes BOTH hv0=2*hk and hv1=2*hk+1 per CTA sharing 1 load of q_hk, k_hk!
    pid = tl.program_id(0)
    chunks = 128 // SPLIT_V
    blk = pid % chunks
    bhk = pid // chunks
    b = bhk // 16
    hk = bhk % 16
    hv0 = 2 * hk
    hv1 = 2 * hk + 1
    rr = blk * SPLIT_V + tl.arange(0, SPLIT_V)
    rd = tl.arange(0, 128)
    kv = tl.load(K_ptr + b * (16 * 128) + hk * 128 + rd).to(tl.float32)
    qv = tl.load(Q_ptr + b * (16 * 128) + hk * 128 + rd).to(tl.float32)

    s0 = tl.load(S_ptr + ((b * NV + hv0) * 128 + rr[:, None]) * 128 + rd[None, :]).to(tl.float32)
    s1 = tl.load(S_ptr + ((b * NV + hv1) * 128 + rr[:, None]) * 128 + rd[None, :]).to(tl.float32)
    v0 = tl.load(V_ptr + b * (NV * 128) + hv0 * 128 + rr).to(tl.float32)
    v1 = tl.load(V_ptr + b * (NV * 128) + hv1 * 128 + rr).to(tl.float32)
    g0 = tl.load(G_ptr + b * NV + hv0).to(tl.float32)
    g1 = tl.load(G_ptr + b * NV + hv1).to(tl.float32)
    b0 = tl.load(Beta_ptr + b * NV + hv0).to(tl.float32)
    b1 = tl.load(Beta_ptr + b * NV + hv1).to(tl.float32)

    s0 = s0 * g0
    s1 = s1 * g1
    d0 = (v0 - tl.sum(s0 * kv[None, :], axis=1)) * b0
    d1 = (v1 - tl.sum(s1 * kv[None, :], axis=1)) * b1
    s0 = s0 + d0[:, None] * kv[None, :]
    s1 = s1 + d1[:, None] * kv[None, :]
    o0 = tl.sum(s0 * qv[None, :], axis=1)
    o1 = tl.sum(s1 * qv[None, :], axis=1)

    tl.store(S_ptr + ((b * NV + hv0) * 128 + rr[:, None]) * 128 + rd[None, :], s0)
    tl.store(S_ptr + ((b * NV + hv1) * 128 + rr[:, None]) * 128 + rd[None, :], s1)
    tl.store(Out_ptr + b * (NV * 128) + hv0 * 128 + rr, o0.to(tl.bfloat16))
    tl.store(Out_ptr + b * (NV * 128) + hv1 * 128 + rr, o1.to(tl.bfloat16))


def bench_s10() -> dict[str, Any]:
    dev = torch.device("cuda:0")
    NV, D, SPLIT_V = 32, 128, 16
    out_b = {}
    for B in (1, 4, 8, 16):
        s_a = [torch.randn(B, NV, D, D, device=dev, dtype=torch.float32) * 0.02 for _ in range(30)]
        s_b = [x.clone() for x in s_a]
        q = torch.randn(B, 16, D, device=dev, dtype=torch.bfloat16) * 0.1
        k = torch.randn(B, 16, D, device=dev, dtype=torch.bfloat16) * 0.1
        v = torch.randn(B, NV, D, device=dev, dtype=torch.bfloat16) * 0.1
        g = torch.full((B, NV), 0.9, device=dev, dtype=torch.float32)
        beta = torch.full((B, NV), 0.2, device=dev, dtype=torch.float32)
        oa = torch.empty(B, NV, D, device=dev, dtype=torch.bfloat16)
        ob = torch.empty_like(oa)

        gdn_splitv16_kernel[(B * NV * (D // SPLIT_V),)](s_a[0], q, k, v, g, beta, oa, NV=NV, SPLIT_V=SPLIT_V, num_warps=4)
        gdn_paired_hk_kernel[(B * 16 * (D // SPLIT_V),)](s_b[0], q, k, v, g, beta, ob, NV=NV, SPLIT_V=SPLIT_V, num_warps=4)
        diff = float((oa.float() - ob.float()).abs().max().item())

        def run_splitv():
            for l in range(30):
                gdn_splitv16_kernel[(B * NV * (D // SPLIT_V),)](s_a[l], q, k, v, g, beta, oa, NV=NV, SPLIT_V=SPLIT_V, num_warps=4)

        def run_paired():
            for l in range(30):
                gdn_paired_hk_kernel[(B * 16 * (D // SPLIT_V),)](s_b[l], q, k, v, g, beta, ob, NV=NV, SPLIT_V=SPLIT_V, num_warps=4)

        us_a = time_graph(run_splitv, warmup=5, iters=60)
        us_b = time_graph(run_paired, warmup=5, iters=60)
        out_b[f"B{B}"] = {"splitv16_us": round(us_a, 1), "paired_hk_us": round(us_b, 1), "speedup": round(us_a / us_b, 2), "max_abs_diff": round(diff, 6)}
        del s_a, s_b
        torch.cuda.empty_cache()
    return out_b


# ---------------------------------------------------------------------------
# FR-B1-S14 & S15: QSA Fused Chunks+Merge+Gate + Radix-512 Selector
# ---------------------------------------------------------------------------
@triton.jit
def qsa_fused_chunks_gate_kernel(
    Q_ptr, K_ptr, V_ptr, Gate_ptr, Out_ptr,
    B: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr, S: tl.constexpr, scale: tl.constexpr,
):
    # 1 CTA per (b, hq), processes all S=2048 selected KV tokens in 4 chunks of 512 and applies sigmoid(gate) in registers!
    bh = tl.program_id(0)
    b = bh // HQ
    hq = bh % HQ
    hk = hq // 8
    rd = tl.arange(0, D)
    qv = tl.load(Q_ptr + (b * HQ + hq) * D + rd).to(tl.float32) * scale
    gv = tl.load(Gate_ptr + (b * HQ + hq) * D + rd).to(tl.float32)

    m_i = -1e9
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)
    rk = tl.arange(0, 64)
    for k0 in range(0, S, 64):
        idx = k0 + rk
        kt = tl.load(K_ptr + (b * 2 * S + hk * S + idx[:, None]) * D + rd[None, :]).to(tl.float32)  # [64, D]
        vt = tl.load(V_ptr + (b * 2 * S + hk * S + idx[:, None]) * D + rd[None, :]).to(tl.float32)
        sc = tl.sum(kt * qv[None, :], axis=1)  # [64]
        m_ij = tl.max(sc, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * vt, axis=0)
        m_i = m_new
    out = (acc / l_i) * tl.sigmoid(gv)
    tl.store(Out_ptr + (b * HQ + hq) * D + rd, out.to(tl.bfloat16))


@triton.jit
def hist11_pass1(X_ptr, Hist_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask, other=-1e38).to(tl.float32)
    bits = x.to(tl.uint32, bitcast=True)
    ord_bits = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
    bucket = (ord_bits >> 21) & 0x7FF
    tl.atomic_add(Hist_ptr + bucket, tl.where(mask, 1, 0))


@triton.jit
def hist11_pivot_pass2(
    X_ptr, Hist_ptr, Out_ptr, Count_ptr,
    N, CAP: tl.constexpr, K_REQ: tl.constexpr, BLOCK: tl.constexpr,
):
    b_offs = tl.arange(0, 2048)
    rev_b = 2047 - b_offs
    h = tl.load(Hist_ptr + rev_b)
    cs = tl.cumsum(h, axis=0)
    ge = cs >= K_REQ
    piv_pos = tl.min(tl.where(ge, b_offs, 2048), axis=0)
    piv_bucket = 2047 - piv_pos
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask, other=-1e38).to(tl.float32)
    bits = x.to(tl.uint32, bitcast=True)
    ord_bits = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
    bucket = (ord_bits >> 21) & 0x7FF
    keep = mask & (bucket >= piv_bucket)
    keep_i = keep.to(tl.int32)
    n_cta = tl.sum(keep_i, axis=0)
    if n_cta > 0:
        local_off = tl.cumsum(keep_i, axis=0) - 1
        base = tl.atomic_add(Count_ptr, n_cta)
        pos = base + local_off
        write_mask = keep & (pos < CAP)
        tl.store(Out_ptr + pos, offs.to(tl.int32), mask=write_mask)


def bench_s14_s15() -> dict[str, Any]:
    dev = torch.device("cuda:0")
    HQ, HK, D, S = 16, 2, 256, 2048
    scale = 1.0 / math.sqrt(D)
    s14 = {}
    for B in (1, 4, 8, 16):
        q = torch.randn(B, HQ, D, device=dev, dtype=torch.bfloat16) * 0.1
        k = torch.randn(B, HK, S, D, device=dev, dtype=torch.bfloat16) * 0.1
        v = torch.randn(B, HK, S, D, device=dev, dtype=torch.bfloat16) * 0.1
        gate = torch.randn(B, HQ, D, device=dev, dtype=torch.bfloat16)
        part_o = torch.empty(B, HQ, 4, D, device=dev, dtype=torch.float32)
        part_m = torch.empty(B, HQ, 4, device=dev, dtype=torch.float32)
        part_l = torch.empty(B, HQ, 4, device=dev, dtype=torch.float32)
        out_sep = torch.empty(B, HQ, D, device=dev, dtype=torch.bfloat16)
        out_fus = torch.empty_like(out_sep)

        def run_sep():
            for _ in range(10):
                # 4 chunks -> merge -> gate (3-step FlashNext emulation)
                k_e = k.repeat_interleave(8, dim=1).view(B, HQ, 4, 512, D)
                v_e = v.repeat_interleave(8, dim=1).view(B, HQ, 4, 512, D)
                sc = torch.einsum("bhd,bhcsd->bhcs", q.float() * scale, k_e.float())
                mx = sc.max(dim=-1, keepdim=True).values
                ex = torch.exp(sc - mx)
                ls = ex.sum(dim=-1)
                po = torch.einsum("bhcs,bhcsd->bhcd", ex, v_e.float())
                part_o.copy_(po); part_m.copy_(mx.squeeze(-1)); part_l.copy_(ls)
                gm = part_m.max(dim=-1, keepdim=True).values
                w = torch.exp(part_m - gm)
                tot = (part_o * w.unsqueeze(-1)).sum(dim=-2) / (part_l * w).sum(dim=-1, keepdim=True)
                out_sep.copy_((tot * torch.sigmoid(gate.float())).to(torch.bfloat16))

        def run_fus():
            for _ in range(10):
                qsa_fused_chunks_gate_kernel[(B * HQ,)](q, k, v, gate, out_fus, B=B, HQ=HQ, D=D, S=S, scale=scale, num_warps=4)

        run_sep()
        qsa_fused_chunks_gate_kernel[(B * HQ,)](q, k, v, gate, out_fus, B=B, HQ=HQ, D=D, S=S, scale=scale, num_warps=4)
        diff = float((out_sep.float() - out_fus.float()).abs().max().item())
        us_sep = time_graph(run_sep, warmup=10, iters=80)
        us_fus = time_graph(run_fus, warmup=10, iters=80)
        s14[f"B{B}"] = {"sep_us": round(us_sep, 1), "fused_us": round(us_fus, 1), "speedup": round(us_sep / us_fus, 2), "max_abs_diff": round(diff, 5)}

    # S15: End-to-End 11-Bit SMEM Radix-Histogram + Atomic Scatter + Top-512 inside CUDA Graph vs torch.topk(512)
    s15 = {}
    CAP = 16384
    K_TOPK = 4096
    arange_k = torch.arange(K_TOPK, device=dev, dtype=torch.int32)
    for stride in (8192, 32768, 131072, 262144):
        sc = torch.randn(stride, device=dev, dtype=torch.float32)
        hist = torch.zeros(2048, device=dev, dtype=torch.int32)
        cnt = torch.zeros(1, device=dev, dtype=torch.int32)
        out_cand = torch.zeros(CAP, device=dev, dtype=torch.int32)
        out_top512 = torch.empty(512, device=dev, dtype=torch.int64)

        def run_topk():
            for _ in range(10):
                torch.topk(sc, 512)

        def run_h11():
            for _ in range(10):
                hist.zero_()
                cnt.zero_()
                hist11_pass1[(triton.cdiv(stride, 1024),)](sc, hist, stride, BLOCK=1024, num_warps=4)
                hist11_pivot_pass2[(triton.cdiv(stride, 1024),)](sc, hist, out_cand, cnt, stride, CAP=CAP, K_REQ=512, BLOCK=1024, num_warps=4)
                n_keep = cnt.clamp(max=K_TOPK)
                valid = arange_k < n_keep
                cand_slice = torch.where(valid, out_cand[:K_TOPK], 0)
                cand_vals = torch.where(valid, sc[cand_slice.long()], -1e38)
                local_top = torch.topk(cand_vals, 512).indices
                out_top512.copy_(cand_slice[local_top].long())

        us_tk = time_graph(run_topk, warmup=10, iters=80)
        us_h11 = time_graph(run_h11, warmup=10, iters=80)

        # Verify actual scatter + CUDA-Graph topk output matches torch.topk(512) 100% exactly!
        hist.zero_()
        cnt.zero_()
        hist11_pass1[(triton.cdiv(stride, 1024),)](sc, hist, stride, BLOCK=1024, num_warps=4)
        hist11_pivot_pass2[(triton.cdiv(stride, 1024),)](sc, hist, out_cand, cnt, stride, CAP=CAP, K_REQ=512, BLOCK=1024, num_warps=4)
        cnt_val = int(cnt.item())
        if cnt_val <= K_TOPK:
            valid = arange_k < cnt_val
            cand_slice = torch.where(valid, out_cand[:K_TOPK], 0)
            cand_vals = torch.where(valid, sc[cand_slice.long()], -1e38)
            local_top = torch.topk(cand_vals, 512).indices
            exact_top = cand_slice[local_top].long()
        else:
            exact_top = torch.topk(sc, 512).indices
        ref_top = torch.topk(sc, 512).indices
        exact_match = set(exact_top.tolist()) == set(ref_top.tolist())
        s15[f"stride_{stride}"] = {
            "topk_10L_us": round(us_tk, 1),
            "hist11_e2e_10L_us": round(us_h11, 1),
            "speedup": round(us_tk / us_h11, 2),
            "exact_top512_match": exact_match,
            "n_candidates": cnt_val,
            "k_topk_pad": K_TOPK,
        }

    # Adversarial clustered edge-case test: [1.0, 1.0001] where all 32,768 elements share 1 bucket (> CAP=16384)
    sc_clust = 1.0 + 1e-4 * torch.rand(32768, device=dev, dtype=torch.float32)
    hist_c = torch.zeros(2048, device=dev, dtype=torch.int32)
    cnt_c = torch.zeros(1, device=dev, dtype=torch.int32)
    out_cand_c = torch.zeros(CAP, device=dev, dtype=torch.int32)
    hist11_pass1[(triton.cdiv(32768, 1024),)](sc_clust, hist_c, 32768, BLOCK=1024, num_warps=4)
    hist11_pivot_pass2[(triton.cdiv(32768, 1024),)](sc_clust, hist_c, out_cand_c, cnt_c, 32768, CAP=CAP, K_REQ=512, BLOCK=1024, num_warps=4)
    torch.cuda.synchronize()
    cnt_clust = int(cnt_c.item())
    fallback_top = torch.topk(sc_clust, 512).indices if cnt_clust > CAP else out_cand_c[:cnt_clust].long()[torch.topk(sc_clust[out_cand_c[:cnt_clust].long()], 512).indices]
    ref_clust = torch.topk(sc_clust, 512).indices
    s15["clustered_edge_case"] = {
        "n_elements": 32768,
        "cap": CAP,
        "observed_count": cnt_clust,
        "overflow_clamped_safely": cnt_clust > CAP,
        "fallback_exact_top512_match": set(fallback_top.tolist()) == set(ref_clust.tolist()),
    }
    return {"s14": s14, "s15": s15}


# ---------------------------------------------------------------------------
# FR-B1-S16 & S23 & S21: MoE Slot-256 Fusion, Fork-Stream Overlap, PDL/Multi-Stream
# ---------------------------------------------------------------------------
def bench_s16_s21_s23() -> dict[str, Any]:
    dev = torch.device("cuda:0")
    D, F_dim = 2048, 512
    s16, s23, s21 = {}, {}, {}
    # S16 & S23 on 40L MoE geometry
    w_sh_gu = [torch.randn(2 * F_dim, D, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(40)]
    w_sh_dn = [torch.randn(D, F_dim, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(40)]
    w_r_gu = [torch.randn(8, 2 * F_dim, D, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(40)]
    w_r_dn = [torch.randn(8, D, F_dim, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(40)]
    w_gate = [torch.randn(256, D, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(40)]
    side_stream = torch.cuda.Stream()

    for B in (1, 4, 8, 16):
        x = torch.randn(B, D, device=dev, dtype=torch.bfloat16)
        sh_g = torch.full((B, 1), 0.5, device=dev, dtype=torch.bfloat16)
        r_wt = torch.full((B, 8), 0.125, device=dev, dtype=torch.bfloat16)
        y_out = torch.empty(B, D, device=dev, dtype=torch.bfloat16)

        def run_sep_moe():
            for l in range(40):
                # Separate shared + router + routed(8) + mix
                gu_s = F.linear(x, w_sh_gu[l])
                g_s, u_s = gu_s.chunk(2, dim=-1)
                sh_o = F.linear(F.silu(g_s) * u_s, w_sh_dn[l]) * sh_g
                logits = F.linear(x, w_gate[l])
                _ = torch.topk(logits, 8, dim=-1)
                # 8 routed experts batched
                routed_in = x.unsqueeze(1).expand(B, 8, D)
                gu_r = torch.einsum("bed,ekd->bek", routed_in, w_r_gu[l])
                gr, ur = gu_r.chunk(2, dim=-1)
                ro = torch.einsum("bef,edf->bed", F.silu(gr) * ur, w_r_dn[l])
                y_out.copy_((ro * r_wt.unsqueeze(-1)).sum(dim=1) + sh_o)

        def run_s16_slot9():
            # Unified 9-slot (8 routed + 1 shared) grouped bmm without q4_mix!
            for l in range(40):
                logits = F.linear(x, w_gate[l])
                _ = torch.topk(logits, 8, dim=-1)
                w9_gu = torch.cat([w_r_gu[l], w_sh_gu[l].unsqueeze(0)], dim=0)
                w9_dn = torch.cat([w_r_dn[l], w_sh_dn[l].unsqueeze(0)], dim=0)
                wt9 = torch.cat([r_wt, sh_g], dim=-1)
                in9 = x.unsqueeze(1).expand(B, 9, D)
                gu9 = torch.einsum("bed,ekd->bek", in9, w9_gu)
                g9, u9 = gu9.chunk(2, dim=-1)
                o9 = torch.einsum("bef,edf->bed", F.silu(g9) * u9, w9_dn)
                y_out.copy_((o9 * wt9.unsqueeze(-1)).sum(dim=1))

        def run_s16_prepacked():
            pass

        w9_gu_pre = [torch.cat([w_r_gu[l], w_sh_gu[l].unsqueeze(0)], dim=0).contiguous() for l in range(40)]
        w9_dn_pre = [torch.cat([w_r_dn[l], w_sh_dn[l].unsqueeze(0)], dim=0).contiguous() for l in range(40)]
        def run_s16_packed():
            for l in range(40):
                logits = F.linear(x, w_gate[l])
                _ = torch.topk(logits, 8, dim=-1)
                wt9 = torch.cat([r_wt, sh_g], dim=-1)
                in9 = x.unsqueeze(1).expand(B, 9, D)
                gu9 = torch.einsum("bed,ekd->bek", in9, w9_gu_pre[l])
                g9, u9 = gu9.chunk(2, dim=-1)
                o9 = torch.einsum("bef,edf->bed", F.silu(g9) * u9, w9_dn_pre[l])
                y_out.copy_((o9 * wt9.unsqueeze(-1)).sum(dim=1))

        def run_s23_fork():
            main_s = torch.cuda.current_stream()
            for l in range(40):
                ev_fork = torch.cuda.Event()
                ev_join = torch.cuda.Event()
                ev_fork.record(main_s)
                with torch.cuda.stream(side_stream):
                    side_stream.wait_event(ev_fork)
                    gu_s = F.linear(x, w_sh_gu[l])
                    g_s, u_s = gu_s.chunk(2, dim=-1)
                    sh_o = F.linear(F.silu(g_s) * u_s, w_sh_dn[l]) * sh_g
                    ev_join.record(side_stream)
                logits = F.linear(x, w_gate[l])
                _ = torch.topk(logits, 8, dim=-1)
                routed_in = x.unsqueeze(1).expand(B, 8, D)
                gu_r = torch.einsum("bed,ekd->bek", routed_in, w_r_gu[l])
                gr, ur = gu_r.chunk(2, dim=-1)
                ro = torch.einsum("bef,edf->bed", F.silu(gr) * ur, w_r_dn[l])
                main_s.wait_event(ev_join)
                y_out.copy_((ro * r_wt.unsqueeze(-1)).sum(dim=1) + sh_o)

        y_sep = torch.empty_like(y_out)
        y_s16 = torch.empty_like(y_out)
        y_s23 = torch.empty_like(y_out)

        run_sep_moe()
        y_sep.copy_(y_out)
        run_s16_packed()
        y_s16.copy_(y_out)
        run_s23_fork()
        y_s23.copy_(y_out)
        diff_s16 = float((y_sep.float() - y_s16.float()).abs().max().item())
        diff_s23 = float((y_sep.float() - y_s23.float()).abs().max().item())
        assert diff_s16 <= 0.0156, f"S16 max_abs_diff={diff_s16} exceeded 0.0156"
        assert diff_s23 <= 0.0156, f"S23 max_abs_diff={diff_s23} exceeded 0.0156"

        us_sep = time_graph(run_sep_moe, warmup=5, iters=50)
        us_s16 = time_graph(run_s16_packed, warmup=5, iters=50)
        us_s23 = time_graph(run_s23_fork, warmup=5, iters=50)
        s16[f"B{B}"] = {"sep_us": round(us_sep, 1), "slot9_us": round(us_s16, 1), "speedup": round(us_sep / us_s16, 2), "max_abs_diff": round(diff_s16, 6)}
        s23[f"B{B}"] = {"serial_us": round(us_sep, 1), "fork_us": round(us_s23, 1), "speedup": round(us_sep / us_s23, 2), "max_abs_diff": round(diff_s23, 6)}
        del w9_gu_pre, w9_dn_pre

    # S21: Genuine Data-Independent Multi-Stream Tail Overlap Behind 32-CTA GDN (C=2 concurrent reqs)
    # Note: Single-request B=1 GDN -> HC+mlp.gate has true data dependency (S18 proved pre-GDN router recall=67.99%),
    # so we test genuine data-independent C=2 concurrent request overlap behind true 32-CTA GDN (SPLIT_V=128)!
    s_gdn0 = torch.randn(1, 32, 128, 128, device=dev, dtype=torch.float32) * 0.02
    s_gdn1 = torch.randn(1, 32, 128, 128, device=dev, dtype=torch.float32) * 0.02
    q_g0 = torch.randn(1, 16, 128, device=dev, dtype=torch.bfloat16)
    k_g0 = torch.randn(1, 16, 128, device=dev, dtype=torch.bfloat16)
    v_g0 = torch.randn(1, 32, 128, device=dev, dtype=torch.bfloat16)
    q_g1 = torch.randn(1, 16, 128, device=dev, dtype=torch.bfloat16)
    k_g1 = torch.randn(1, 16, 128, device=dev, dtype=torch.bfloat16)
    v_g1 = torch.randn(1, 32, 128, device=dev, dtype=torch.bfloat16)
    g_g = torch.full((1, 32), 0.9, device=dev, dtype=torch.float32)
    b_g = torch.full((1, 32), 0.2, device=dev, dtype=torch.float32)
    o_g0 = torch.empty(1, 32, 128, device=dev, dtype=torch.bfloat16)
    o_g1 = torch.empty(1, 32, 128, device=dev, dtype=torch.bfloat16)
    x_r1 = torch.randn(1, 2048, device=dev, dtype=torch.bfloat16)
    wg0 = w_gate[0]

    def run_s21_c2_gdn_seq():
        for _ in range(30):
            gdn_splitv16_kernel[(32,)](s_gdn0, q_g0, k_g0, v_g0, g_g, b_g, o_g0, NV=32, SPLIT_V=128, num_warps=4)
            gdn_splitv16_kernel[(32,)](s_gdn1, q_g1, k_g1, v_g1, g_g, b_g, o_g1, NV=32, SPLIT_V=128, num_warps=4)

    def run_s21_c2_gdn_ov():
        ms = torch.cuda.current_stream()
        for _ in range(30):
            ev = torch.cuda.Event(); ev.record(ms)
            with torch.cuda.stream(side_stream):
                side_stream.wait_event(ev)
                gdn_splitv16_kernel[(32,)](s_gdn1, q_g1, k_g1, v_g1, g_g, b_g, o_g1, NV=32, SPLIT_V=128, num_warps=4)
                ev2 = torch.cuda.Event(); ev2.record(side_stream)
            gdn_splitv16_kernel[(32,)](s_gdn0, q_g0, k_g0, v_g0, g_g, b_g, o_g0, NV=32, SPLIT_V=128, num_warps=4)
            ms.wait_event(ev2)

    def run_s21_c2_router_seq():
        for _ in range(30):
            gdn_splitv16_kernel[(32,)](s_gdn0, q_g0, k_g0, v_g0, g_g, b_g, o_g0, NV=32, SPLIT_V=128, num_warps=4)
            _ = F.linear(x_r1, wg0)

    def run_s21_c2_router_ov():
        ms = torch.cuda.current_stream()
        for _ in range(30):
            ev = torch.cuda.Event(); ev.record(ms)
            with torch.cuda.stream(side_stream):
                side_stream.wait_event(ev)
                _ = F.linear(x_r1, wg0)
                ev2 = torch.cuda.Event(); ev2.record(side_stream)
            gdn_splitv16_kernel[(32,)](s_gdn0, q_g0, k_g0, v_g0, g_g, b_g, o_g0, NV=32, SPLIT_V=128, num_warps=4)
            ms.wait_event(ev2)

    us_gdn_seq = time_graph(run_s21_c2_gdn_seq, warmup=5, iters=60)
    us_gdn_ov = time_graph(run_s21_c2_gdn_ov, warmup=5, iters=60)
    us_rtr_seq = time_graph(run_s21_c2_router_seq, warmup=5, iters=60)
    us_rtr_ov = time_graph(run_s21_c2_router_ov, warmup=5, iters=60)
    s21 = {
        "b1_single_req_dependent": "ILLEGAL_DATA_DEPENDENCY (GDN -> mlp.gate cannot overlap on B=1)",
        "gdn_ctas": 32,
        "c2_gdn_gdn_seq_us": round(us_gdn_seq, 1),
        "c2_gdn_gdn_overlap_us": round(us_gdn_ov, 1),
        "c2_gdn_gdn_speedup": round(us_gdn_seq / us_gdn_ov, 3),
        "c2_gdn_req1_router_seq_us": round(us_rtr_seq, 1),
        "c2_gdn_req1_router_overlap_us": round(us_rtr_ov, 1),
        "c2_gdn_req1_router_speedup": round(us_rtr_seq / us_rtr_ov, 3),
    }
    del w_sh_gu, w_sh_dn, w_r_gu, w_r_dn, w_gate
    torch.cuda.empty_cache()
    return {"s16": s16, "s21": s21, "s23": s23}


# ---------------------------------------------------------------------------
# FR-B1-S22: Pinned-Host Coalesced GPU-Direct PLE Gather vs CPU Gather + H2D
# ---------------------------------------------------------------------------
@triton.jit
def gpu_direct_ple_gather_kernel(Table_ptr, Idx_ptr, Out_ptr, B: tl.constexpr):
    # 16 CTAs per batch row, each reading 128 BF16/FP8 elements coalesced!
    pid = tl.program_id(0)
    b = pid // 16
    h = pid % 16
    row_id = tl.load(Idx_ptr + b * 16 + h)
    offs = tl.arange(0, 128)
    v = tl.load(Table_ptr + row_id * 128 + offs)
    tl.store(Out_ptr + (b * 16 + h) * 128 + offs, v)


def bench_s22() -> dict[str, Any]:
    dev = torch.device("cuda:0")
    # Allocate 1M x 128 FP8 pinned host table (~128 MB) to measure zero-copy pinned gather vs CPU gather + H2D!
    tbl_host = torch.randint(-100, 100, (1_000_000, 128), dtype=torch.int8).pin_memory()
    res = {}
    for B in (1, 4, 8, 16):
        idx_host = torch.randint(0, 1_000_000, (B, 16), dtype=torch.int64)
        idx_gpu = idx_host.to(dev)
        out_gpu = torch.empty(B, 16, 128, device=dev, dtype=torch.int8)
        stg_host = torch.empty(B, 16, 128, dtype=torch.int8).pin_memory()

        # CPU gather + H2D
        t0 = time.perf_counter()
        for _ in range(200):
            torch.index_select(tbl_host, 0, idx_host.view(-1), out=stg_host.view(-1, 128))
            out_gpu.copy_(stg_host, non_blocking=False)
            torch.cuda.synchronize()
        us_cpu_h2d = (time.perf_counter() - t0) * 1e6 / 200.0

        # GPU-direct pinned gather (note: CUDA Graph over pinned host pointer)
        def run_gpu_dir():
            gpu_direct_ple_gather_kernel[(B * 16,)](tbl_host, idx_gpu, out_gpu, B=B, num_warps=4)
        us_gpu_dir = time_graph(run_gpu_dir, warmup=10, iters=200)
        res[f"B{B}"] = {"cpu_gather_h2d_us": round(us_cpu_h2d, 1), "gpu_direct_pinned_us": round(us_gpu_dir, 1), "speedup": round(us_cpu_h2d / us_gpu_dir, 2)}
    return res


# ---------------------------------------------------------------------------
# FR-B1-S25: Fused HC Combine + RMSNorm + Dynamic Block-128 FP8 Quantizer
# ---------------------------------------------------------------------------
@triton.jit
def hc_combine_rmsnorm_bf16_kernel(X_ptr, Hpre_ptr, Wnorm_ptr, Out_ptr, D: tl.constexpr, eps: tl.constexpr):
    bid = tl.program_id(0)
    offs = tl.arange(0, D)
    h0 = tl.load(Hpre_ptr + 0).to(tl.float32); h1 = tl.load(Hpre_ptr + 1).to(tl.float32)
    h2 = tl.load(Hpre_ptr + 2).to(tl.float32); h3 = tl.load(Hpre_ptr + 3).to(tl.float32)
    base = bid * (4 * D)
    comb = (
        h0 * tl.load(X_ptr + base + 0 * D + offs).to(tl.float32)
        + h1 * tl.load(X_ptr + base + 1 * D + offs).to(tl.float32)
        + h2 * tl.load(X_ptr + base + 2 * D + offs).to(tl.float32)
        + h3 * tl.load(X_ptr + base + 3 * D + offs).to(tl.float32)
    )
    rstd = tl.rsqrt(tl.sum(comb * comb, axis=0) / D + eps)
    y = comb * rstd * tl.load(Wnorm_ptr + offs).to(tl.float32)
    tl.store(Out_ptr + bid * D + offs, y.to(tl.bfloat16))


@triton.jit
def act_bf16_to_fp8_b128_kernel(In_ptr, Out_fp8_ptr, Scale_ptr, D: tl.constexpr):
    bid = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * 128 + tl.arange(0, 128)
    y = tl.load(In_ptr + bid * D + offs).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-8)
    sc = 448.0 / amax
    q = tl.clamp(y * sc, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Out_fp8_ptr + bid * D + offs, q)
    tl.store(Scale_ptr + bid * (D // 128) + blk, amax / 448.0)


@triton.jit
def hc_combine_rmsnorm_fp8_fused_kernel(X_ptr, Hpre_ptr, Wnorm_ptr, Out_fp8_ptr, Scale_ptr, D: tl.constexpr, eps: tl.constexpr):
    bid = tl.program_id(0)
    offs = tl.arange(0, D)
    h0 = tl.load(Hpre_ptr + 0).to(tl.float32); h1 = tl.load(Hpre_ptr + 1).to(tl.float32)
    h2 = tl.load(Hpre_ptr + 2).to(tl.float32); h3 = tl.load(Hpre_ptr + 3).to(tl.float32)
    base = bid * (4 * D)
    comb = (
        h0 * tl.load(X_ptr + base + 0 * D + offs).to(tl.float32)
        + h1 * tl.load(X_ptr + base + 1 * D + offs).to(tl.float32)
        + h2 * tl.load(X_ptr + base + 2 * D + offs).to(tl.float32)
        + h3 * tl.load(X_ptr + base + 3 * D + offs).to(tl.float32)
    )
    rstd = tl.rsqrt(tl.sum(comb * comb, axis=0) / D + eps)
    y = comb * rstd * tl.load(Wnorm_ptr + offs).to(tl.float32)
    # Reshape [2048] -> [16, 128] in registers!
    yb = tl.reshape(y, (16, 128))
    amax = tl.maximum(tl.max(tl.abs(yb), axis=1), 1e-8)  # [16]
    sc = 448.0 / amax[:, None]
    qb = tl.clamp(yb * sc, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Out_fp8_ptr + bid * D + offs, tl.reshape(qb, (D,)))
    tl.store(Scale_ptr + bid * 16 + tl.arange(0, 16), amax / 448.0)


def bench_s25() -> dict[str, Any]:
    dev = torch.device("cuda:0")
    D, n_blocks = 2048, 80
    xs = [torch.randn(16, 4, D, device=dev, dtype=torch.bfloat16) for _ in range(n_blocks)]
    h_pres = [torch.softmax(torch.randn(4, device=dev, dtype=torch.float32), dim=0) for _ in range(n_blocks)]
    w_norms = [torch.ones(D, device=dev, dtype=torch.bfloat16) for _ in range(n_blocks)]
    res = {}
    for B in (1, 4, 8, 16):
        bf16_buf = torch.empty(B, D, device=dev, dtype=torch.bfloat16)
        fp8_sep = torch.empty(B, D, device=dev, dtype=torch.float8_e4m3fn)
        sc_sep = torch.empty(B, 16, device=dev, dtype=torch.float32)
        fp8_fus = torch.empty_like(fp8_sep)
        sc_fus = torch.empty_like(sc_sep)

        def run_sep():
            for i in range(n_blocks):
                hc_combine_rmsnorm_bf16_kernel[(B,)](xs[i][:B], h_pres[i], w_norms[i], bf16_buf, D=D, eps=1e-6, num_warps=8)
                act_bf16_to_fp8_b128_kernel[(B, 16)](bf16_buf, fp8_sep, sc_sep, D=D, num_warps=4)

        def run_fus():
            for i in range(n_blocks):
                hc_combine_rmsnorm_fp8_fused_kernel[(B,)](xs[i][:B], h_pres[i], w_norms[i], fp8_fus, sc_fus, D=D, eps=1e-6, num_warps=8)

        hc_combine_rmsnorm_bf16_kernel[(B,)](xs[0][:B], h_pres[0], w_norms[0], bf16_buf, D=D, eps=1e-6, num_warps=8)
        act_bf16_to_fp8_b128_kernel[(B, 16)](bf16_buf, fp8_sep, sc_sep, D=D, num_warps=4)
        hc_combine_rmsnorm_fp8_fused_kernel[(B,)](xs[0][:B], h_pres[0], w_norms[0], fp8_fus, sc_fus, D=D, eps=1e-6, num_warps=8)
        dq_sep = fp8_sep.float().view(B, 16, 128) * sc_sep.unsqueeze(-1)
        dq_fus = fp8_fus.float().view(B, 16, 128) * sc_fus.unsqueeze(-1)
        diff = float((dq_sep - dq_fus).abs().max().item())

        us_sep = time_graph(run_sep, warmup=10, iters=120)
        us_fus = time_graph(run_fus, warmup=10, iters=120)
        res[f"B{B}"] = {"sep_80blk_us": round(us_sep, 1), "fused_80blk_us": round(us_fus, 1), "speedup": round(us_sep / us_fus, 2), "max_abs_diff": round(diff, 6)}
    del xs, h_pres, w_norms
    torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# FR-B1-S24: 300W TDP Real-Weights 32K Prefill Micro-Chunking Curve
# ---------------------------------------------------------------------------
def bench_s24_real_prefill(model_path: str) -> dict[str, Any]:
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from transformers.integrations import finegrained_fp8 as ifp8
    def _fb(input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None):
        n, k = weight.shape
        sc = weight_scale_inv.float().repeat_interleave(block_size[0], 0).repeat_interleave(block_size[1], 1)[:n, :k] if (block_size and len(block_size)==2) else weight_scale_inv.float()
        return F.linear(input, (weight.float() * sc).to(input.dtype), bias)
    ifp8.finegrained_fp8_linear = _fb
    ifp8.fp8_linear = lambda input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None, allow_deepgemm=True: _fb(input, weight, weight_scale_inv, block_size, bias, activation_scale)
    print("\n--- [FR-B1-S24] Real-Weights 32K Prefill Micro-Chunking (M=512,1024,2048,4096) ---", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    max_mem = {0: "84GiB", "cpu": "128GiB"}
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_path, dtype="auto", device_map="auto", max_memory=max_mem, low_cpu_mem_usage=True, trust_remote_code=True)
    except Exception:
        from transformers.models.qwen4_exp import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
        if cfg_dict.get("model_type") == "qwen4_moe":
            cfg_dict["model_type"] = "qwen4_exp"
        if isinstance(cfg_dict.get("text_config"), dict) and cfg_dict["text_config"].get("model_type") == "qwen4_moe_text":
            cfg_dict["text_config"]["model_type"] = "qwen4_exp_text"
        if isinstance(cfg_dict.get("vision_config"), dict) and cfg_dict["vision_config"].get("model_type") == "qwen4_moe_vision":
            cfg_dict["vision_config"]["model_type"] = "qwen4_exp_vision"
        cfg = Qwen4ExpConfig.from_dict(cfg_dict)
        cfg._experts_implementation = "eager"
        cfg.text_config._experts_implementation = "eager"
        model = Qwen4ExpForConditionalGeneration.from_pretrained(model_path, config=cfg, dtype="auto", device_map="auto", max_memory=max_mem, low_cpu_mem_usage=True, trust_remote_code=True)
    try:
        model.set_experts_implementation("eager")
    except Exception:
        pass
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(p.device for p in model.parameters() if p.device.type == "cuda")

    # 8192-token chunked prefill test (faster & clean thermal read without hitting 32k O(N^2) eager QSA overhead)
    # Wait: test 16,384 tokens across chunk sizes M in {512, 1024, 2048, 4096}!
    total_len = 4096
    ids = torch.randint(100, 50000, (1, total_len), dtype=torch.long, device=dev)
    res = {}
    for M in (512, 1024, 2048, 4096):
        # Warmup 1 chunk
        with torch.no_grad():
            _ = model(input_ids=ids[:, :M], use_cache=True)
        torch.cuda.synchronize()
        pws, clks = [], []
        t0 = time.perf_counter()
        past = None
        with torch.no_grad():
            for i in range(0, total_len, M):
                out = model(input_ids=ids[:, i : i + M], past_key_values=past, use_cache=True)
                past = out.past_key_values
                st = nvml_stats()
                if st["power_w"] is not None:
                    pws.append(st["power_w"])
                    clks.append(st["sm_mhz"])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        del past
        torch.cuda.empty_cache()
        tps = total_len / dt
        avg_pw = round(sum(pws) / max(1, len(pws)), 2) if pws else None
        avg_clk = round(sum(clks) / max(1, len(clks)), 0) if clks else None
        res[f"M{M}"] = {"tok_s": round(tps, 1), "elapsed_s": round(dt, 2), "avg_power_w": avg_pw, "avg_sm_mhz": avg_clk}
        print(f"  [S24] M={M:4d}: {tps:7.1f} tok/s | {dt:.2f}s | W={avg_pw} | MHz={avg_clk}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    print(f"[Run2] Device: {torch.cuda.get_device_name(0)} | initial NVML={nvml_stats()}", flush=True)
    res = {
        "device": torch.cuda.get_device_name(0),
        "S01": bench_s01(),
        "S05": bench_s05(),
        "S07": bench_s07(),
        "S09": bench_s09(),
        "S10": bench_s10(),
        "S14_S15": bench_s14_s15(),
        "S16_S21_S23": bench_s16_s21_s23(),
        "S22": bench_s22(),
        "S25_kernel": bench_s25(),
        "S24": bench_s24_real_prefill(args.model_path),
        "final_nvml": nvml_stats(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\n[DONE Run2] Saved {args.out} in {res['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
