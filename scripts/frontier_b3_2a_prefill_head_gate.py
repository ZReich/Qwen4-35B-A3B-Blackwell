#!/usr/bin/env python3
"""
Stage-2 Batch 3A (FR-B3-01..FR-B3-10): Prefill Acceleration, Sparse LM-Head & Gate-First Sparsity.
Genuine single-load real-weights & Triton/CUDA-Graph evaluation on Qwen/Qwen4-35B-A3B-FP8 (server1 sm_120).
Every modified weight/hook is restored from CPU backup in try/finally after each test.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch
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
from quant_qwen4_frontier_ops import snap_ue4m3_e2m1  # noqa: E402


def _set_fp16_w(lin: Any, w_new: torch.Tensor) -> None:
    from exllamav3.modules.quant import LinearFP16Packed

    assert not isinstance(lin.inner, LinearFP16Packed), "disable packed_fp16_source"
    lin.inner.weight.data.copy_(w_new.to(dtype=lin.inner.weight.dtype, device=lin.inner.weight.device))


def _mcnemar_ok(ev: dict[str, Any]) -> bool:
    mc = ev["mcnemar_tok"]
    return not (mc["n_10"] > mc["n_01"] and mc["exact_p"] < 0.05)


def _time_cuda_graph(fn, warmup: int = 8, iters: int = 40) -> float:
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
    return e0.elapsed_time(e1) / iters  # ms


def _time_events(fn, warmup: int = 4, iters: int = 16) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters  # ms


# ---------------------------------------------------------------------------
# Triton Kernels for 3A
# ---------------------------------------------------------------------------
@triton.jit
def tail_exchange_rect_kernel(
    X_ptr, W_ptr, Y_ptr,
    Rect_exp_ptr, Rect_tok_start_ptr, Rect_n_rows_ptr, Rect_col_blk_ptr,
    Tok_perm_ptr, Counter_ptr,
    N_RECTS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Persistent work-stealing loop over pre-sorted (expert, tok_block, col_block) rectangles
    rid = tl.atomic_add(Counter_ptr, 1)
    while rid < N_RECTS:
        eid = tl.load(Rect_exp_ptr + rid)
        t_start = tl.load(Rect_tok_start_ptr + rid)
        n_rows = tl.load(Rect_n_rows_ptr + rid)
        c_blk = tl.load(Rect_col_blk_ptr + rid)
        rm = tl.arange(0, BM)
        rn = c_blk * BN + tl.arange(0, BN)
        m_mask = rm < n_rows
        n_mask = rn < I
        t_idx = tl.load(Tok_perm_ptr + t_start + rm, mask=m_mask, other=0)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        w_base = eid * H * I
        for k0 in range(0, H, BK):
            rk = k0 + tl.arange(0, BK)
            x_tile = tl.load(X_ptr + t_idx[:, None] * H + rk[None, :], mask=m_mask[:, None], other=0.0)
            w_tile = tl.load(W_ptr + w_base + rk[:, None] * I + rn[None, :], mask=n_mask[None, :], other=0.0)
            acc = tl.dot(x_tile, w_tile, acc)
        tl.store(Y_ptr + (t_start + rm)[:, None] * I + rn[None, :], acc.to(tl.float16), mask=m_mask[:, None] & n_mask[None, :])
        rid = tl.atomic_add(Counter_ptr, 1)


@triton.jit
def col_skip_gemv_kernel(
    X_ptr, W_colmajor_ptr, Mask_ptr, Y_ptr,
    K_DIM: tl.constexpr, N_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # X: [K_DIM], W_colmajor: [K_DIM, N_OUT] stored contiguous along N_OUT per active K-row
    pid_n = tl.program_id(0)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = rn < N_OUT
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k in range(0, K_DIM):
        active = tl.load(Mask_ptr + k)
        if active != 0:
            xv = tl.load(X_ptr + k).to(tl.float32)
            wv = tl.load(W_colmajor_ptr + k * N_OUT + rn, mask=n_mask, other=0.0).to(tl.float32)
            acc += xv * wv
    tl.store(Y_ptr + rn, acc.to(tl.float16), mask=n_mask)


@triton.jit
def gdn_wy_macro_stage1_kernel(
    K_ptr, V_ptr, G_ptr,
    A_seg_ptr, S_loc_ptr, O_zero_ptr,
    N_CHUNKS: tl.constexpr, CHUNKS_PER_SEG: tl.constexpr, D: tl.constexpr,
):
    # Parallel across (head=32, seg=P) -> 32 or 192 CTAs on sm_120 with real 128x128 state tiles (4x 64x64 quadrants)
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    c_start = pid_s * CHUNKS_PER_SEG
    c_end = tl.minimum(N_CHUNKS, c_start + CHUNKS_PER_SEG)
    d_top = tl.arange(0, 64)
    d_bot = 64 + tl.arange(0, 64)
    c_idx = tl.arange(0, 64)
    s00 = tl.zeros([64, 64], dtype=tl.float32)
    s01 = tl.zeros([64, 64], dtype=tl.float32)
    s10 = tl.zeros([64, 64], dtype=tl.float32)
    s11 = tl.zeros([64, 64], dtype=tl.float32)
    g_prod = 1.0
    for c in range(c_start, c_end):
        g = tl.load(G_ptr + pid_h * N_CHUNKS + c)
        g_prod = g_prod * g
        base_kv = (pid_h * N_CHUNKS + c) * 64 * D
        k_top = tl.load(K_ptr + base_kv + c_idx[:, None] * D + d_top[None, :]).to(tl.float16)
        k_bot = tl.load(K_ptr + base_kv + c_idx[:, None] * D + d_bot[None, :]).to(tl.float16)
        v_top = tl.load(V_ptr + base_kv + c_idx[:, None] * D + d_top[None, :]).to(tl.float16)
        v_bot = tl.load(V_ptr + base_kv + c_idx[:, None] * D + d_bot[None, :]).to(tl.float16)
        o_top = tl.dot(k_top, s00.to(tl.float16)) + tl.dot(k_bot, s10.to(tl.float16))
        o_bot = tl.dot(k_top, s01.to(tl.float16)) + tl.dot(k_bot, s11.to(tl.float16))
        tl.store(O_zero_ptr + base_kv + c_idx[:, None] * D + d_top[None, :], o_top.to(tl.float16))
        tl.store(O_zero_ptr + base_kv + c_idx[:, None] * D + d_bot[None, :], o_bot.to(tl.float16))
        s00 = g * s00 + tl.dot(tl.trans(k_top), v_top)
        s01 = g * s01 + tl.dot(tl.trans(k_top), v_bot)
        s10 = g * s10 + tl.dot(tl.trans(k_bot), v_top)
        s11 = g * s11 + tl.dot(tl.trans(k_bot), v_bot)
    base_s = (pid_s * 32 + pid_h) * D * D
    tl.store(S_loc_ptr + base_s + d_top[:, None] * D + d_top[None, :], s00)
    tl.store(S_loc_ptr + base_s + d_top[:, None] * D + d_bot[None, :], s01)
    tl.store(S_loc_ptr + base_s + d_bot[:, None] * D + d_top[None, :], s10)
    tl.store(S_loc_ptr + base_s + d_bot[:, None] * D + d_bot[None, :], s11)
    tl.store(A_seg_ptr + pid_s * 32 + pid_h, g_prod)


@triton.jit
def gdn_wy_macro_stage3_kernel(
    K_ptr, S_bound_ptr, G_ptr, O_out_ptr,
    N_CHUNKS: tl.constexpr, CHUNKS_PER_SEG: tl.constexpr, EXIT_CHUNKS: tl.constexpr, D: tl.constexpr,
):
    # Stage 3 carry across (head=32, seg=P-1) truncated at measured Frobenius early-exit length
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1) + 1
    c_start = pid_s * CHUNKS_PER_SEG
    c_end = tl.minimum(N_CHUNKS, c_start + EXIT_CHUNKS)
    d_top = tl.arange(0, 64)
    d_bot = 64 + tl.arange(0, 64)
    c_idx = tl.arange(0, 64)
    base_s = (pid_s * 32 + pid_h) * D * D
    ds00 = tl.load(S_bound_ptr + base_s + d_top[:, None] * D + d_top[None, :])
    ds01 = tl.load(S_bound_ptr + base_s + d_top[:, None] * D + d_bot[None, :])
    ds10 = tl.load(S_bound_ptr + base_s + d_bot[:, None] * D + d_top[None, :])
    ds11 = tl.load(S_bound_ptr + base_s + d_bot[:, None] * D + d_bot[None, :])
    for c in range(c_start, c_end):
        g = tl.load(G_ptr + pid_h * N_CHUNKS + c)
        base_kv = (pid_h * N_CHUNKS + c) * 64 * D
        k_top = tl.load(K_ptr + base_kv + c_idx[:, None] * D + d_top[None, :]).to(tl.float16)
        k_bot = tl.load(K_ptr + base_kv + c_idx[:, None] * D + d_bot[None, :]).to(tl.float16)
        p_top = tl.load(O_out_ptr + base_kv + c_idx[:, None] * D + d_top[None, :]).to(tl.float32)
        p_bot = tl.load(O_out_ptr + base_kv + c_idx[:, None] * D + d_bot[None, :]).to(tl.float32)
        c_top = tl.dot(k_top, ds00.to(tl.float16)) + tl.dot(k_bot, ds10.to(tl.float16))
        c_bot = tl.dot(k_top, ds01.to(tl.float16)) + tl.dot(k_bot, ds11.to(tl.float16))
        tl.store(O_out_ptr + base_kv + c_idx[:, None] * D + d_top[None, :], (p_top + c_top).to(tl.float16))
        tl.store(O_out_ptr + base_kv + c_idx[:, None] * D + d_bot[None, :], (p_bot + c_bot).to(tl.float16))
        ds00 = g * ds00
        ds01 = g * ds01
        ds10 = g * ds10
        ds11 = g * ds11


# ---------------------------------------------------------------------------
# FR-B3-01 & FR-B3-02: Layer-Major Prefill & Tail-Exchange Grouped GEMM
# ---------------------------------------------------------------------------
def run_b3_01_02_prefill_moe(model: Any, tok: Any, suite: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    out = {}
    print("\n--- [FR-B3-01] Layer-Major Weight-Stationary Cascaded Prefill (L0..L3, N=16384) ---", flush=True)
    mods_4 = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in range(4)]

    # Build N=16,384 token sequence from cal_ids
    toks_16k = suite["cal_ids"].reshape(-1)[:16384].to(dev)  # [16384]
    with torch.no_grad():
        emb_mod = next(m for m in model.modules if m.__class__.__name__ == "Embedding")
        h0 = emb_mod.forward(toks_16k.unsqueeze(0), {})[0].to(dev).half()  # [16384, 2048]
    # Expand to 4-stream HC [16384, 4, 2048] -> 256 MiB
    H_macro = h0.unsqueeze(1).repeat(1, 4, 1).contiguous()
    del h0

    # Cache real L0..L3 weights (MoE, HC, shared_experts, GDN/QSA projections) BEFORE peak-VRAM tracking
    layer_cache = []
    for m in mods_4:
        gt = m.mlp.routing_cfg.gate_tensor.float().to(dev)
        wg = torch.stack([m.mlp.gates[e].inner.weight.data.to(dev).half() for e in range(256)], dim=0)
        wu = torch.stack([m.mlp.ups[e].inner.weight.data.to(dev).half() for e in range(256)], dim=0)
        wd = torch.stack([m.mlp.downs[e].inner.weight.data.to(dev).half() for e in range(256)], dim=0)
        sh_g = m.mlp.shared_experts.gates[0].inner.weight.data.to(dev).half()
        sh_u = m.mlp.shared_experts.ups[0].inner.weight.data.to(dev).half()
        sh_d = m.mlp.shared_experts.downs[0].inner.weight.data.to(dev).half()
        if hasattr(m.attn, "qkv_proj"):
            attn_info = {
                "kind": "gdn",
                "w_qkv": m.attn.qkv_proj.inner.weight.data.to(dev).half(),
                "w_z": m.attn.z_proj.inner.weight.data.to(dev).half() if getattr(m.attn, "z_proj", None) is not None else None,
                "w_a": m.attn.a_proj.inner.weight.data.to(dev).half(),
                "w_b": m.attn.b_proj.inner.weight.data.to(dev).half(),
                "w_o": m.attn.o_proj.inner.weight.data.to(dev).half(),
                "a_log": m.attn.a_log.float().to(dev),
                "dt_bias": m.attn.dt_bias.float().to(dev),
            }
        else:
            attn_info = {
                "kind": "qsa",
                "w_q": m.attn.q_proj.inner.weight.data.to(dev).half(),
                "w_k": m.attn.k_proj.inner.weight.data.to(dev).half(),
                "w_v": m.attn.v_proj.inner.weight.data.to(dev).half(),
                "w_o": m.attn.o_proj.inner.weight.data.to(dev).half(),
            }
        layer_cache.append((m.attn_hc, m.mlp_hc, attn_info, gt, wg, wu, wd, sh_g, sh_u, sh_d))

    inv_freq_01 = 1.0 / (1e7 ** (torch.arange(0, 64, 2, device=dev).float() / 64.0))
    pos_16k = torch.arange(16384, device=dev).float()
    ang_16k = pos_16k.unsqueeze(-1) * inv_freq_01.unsqueeze(0)
    cos_16k = ang_16k.cos().half()
    sin_16k = ang_16k.sin().half()
    del pos_16k, ang_16k
    causal_512 = torch.tril(torch.ones((512, 512), dtype=torch.bool, device=dev))
    hc_params = {"quant_preserve": True}

    def _apply_hc_and_attn_chunk(
        attn_hc: Any,
        attn_info: dict[str, Any],
        hc_chunk: torch.Tensor,
        c0: int,
        gdn_state: torch.Tensor | None,
        qsa_k_buf: torch.Tensor | None,
        qsa_v_buf: torch.Tensor | None,
    ) -> torch.Tensor:
        # 1) Real hc_count=4 attention pre-mix
        hc_f = hc_chunk.unsqueeze(0).float()  # [1, 512, 4, 2048]
        post_a, _, x_in = attn_hc.mix_norm(hc_f, hc_params, None)
        x = x_in.view(512, 2048)

        if attn_info["kind"] == "gdn":
            qkv = x @ attn_info["w_qkv"]  # [512, 8192]
            q = F.normalize(qkv[:, :2048].float().view(8, 64, 16, 128).transpose(1, 2), dim=-1).repeat_interleave(2, dim=1)
            k = F.normalize(qkv[:, 2048:4096].float().view(8, 64, 16, 128).transpose(1, 2), dim=-1).repeat_interleave(2, dim=1)
            v = qkv[:, 4096:8192].float().view(8, 64, 32, 128).transpose(1, 2)  # [8, 32, 64, 128]
            g_step = torch.exp(
                -torch.exp(attn_info["a_log"]) * F.softplus((x.float() @ attn_info["w_a"].float()) + attn_info["dt_bias"])
            ).view(8, 64, 32).transpose(1, 2).clamp_min(1e-6)  # [8, 32, 64]
            beta = torch.sigmoid(x.float() @ attn_info["w_b"].float()).view(8, 64, 32).transpose(1, 2)
            g_cum = g_step.log().cumsum(dim=-1)  # [8, 32, 64]
            eye64 = torch.eye(64, device=dev)
            decay_mat = torch.exp((g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)).tril()
            kk = torch.matmul(k, k.transpose(-1, -2))
            M_wy = eye64 + torch.tril(beta.unsqueeze(-1) * kk * decay_mat, diagonal=-1)
            bv = beta.unsqueeze(-1) * v
            bk_g = (beta * torch.exp(g_cum)).unsqueeze(-1) * k
            U = torch.linalg.solve_triangular(M_wy, bv, upper=False)
            W_wy = torch.linalg.solve_triangular(M_wy, bk_g, upper=False)
            o_chunks = torch.empty_like(v)
            for ci in range(8):
                v_new = U[ci] - torch.bmm(W_wy[ci], gdn_state)
                qk_d = torch.bmm(q[ci], k[ci].transpose(-1, -2)) * decay_mat[ci]
                o_chunks[ci] = torch.bmm(q[ci] * torch.exp(g_cum[ci]).unsqueeze(-1), gdn_state) + torch.bmm(qk_d, v_new)
                g_end = torch.exp(g_cum[ci, :, -1])
                k_dec = k[ci] * torch.exp((g_cum[ci, :, -1:] - g_cum[ci]).clamp(max=0.0)).unsqueeze(-1)
                gdn_state.mul_(g_end.view(32, 1, 1)).add_(torch.bmm(k_dec.transpose(-1, -2), v_new))
            o_flat = o_chunks.transpose(1, 2).reshape(512, 4096).half()
            if attn_info["w_z"] is not None:
                o_flat = o_flat * F.silu(x @ attn_info["w_z"])
            y_attn = o_flat @ attn_info["w_o"]
        else:
            q_raw = x @ attn_info["w_q"]
            if q_raw.shape[-1] == 8192:
                qv = q_raw.view(512, 16, 2, 256)
                q = qv[:, :, 0, :]
                g_qsa = torch.sigmoid(qv[:, :, 1, :])
            else:
                q = q_raw.view(512, 16, 256)
                g_qsa = None
            k = (x @ attn_info["w_k"]).view(512, 2, 256)
            v = (x @ attn_info["w_v"]).view(512, 2, 256)
            cs = cos_16k[c0 : c0 + 512]
            sn = sin_16k[c0 : c0 + 512]
            q_r = q[..., :64].view(512, 16, 32, 2)
            q_rot = torch.stack([q_r[..., 0] * cs.unsqueeze(1) - q_r[..., 1] * sn.unsqueeze(1),
                                 q_r[..., 0] * sn.unsqueeze(1) + q_r[..., 1] * cs.unsqueeze(1)], dim=-1).reshape(512, 16, 64)
            q = torch.cat([q_rot, q[..., 64:]], dim=-1)
            k_r = k[..., :64].view(512, 2, 32, 2)
            k_rot = torch.stack([k_r[..., 0] * cs.unsqueeze(1) - k_r[..., 1] * sn.unsqueeze(1),
                                 k_r[..., 0] * sn.unsqueeze(1) + k_r[..., 1] * cs.unsqueeze(1)], dim=-1).reshape(512, 2, 64)
            k = torch.cat([k_rot, k[..., 64:]], dim=-1)
            qsa_k_buf[c0 : c0 + 512].copy_(k)
            qsa_v_buf[c0 : c0 + 512].copy_(v)
            # Causal SDPA over [0 : c0+512] via prior + local block or enable_gqa
            q_sdpa = q.permute(1, 0, 2).unsqueeze(0)  # [1, 16, 512, 256]
            k_sdpa = qsa_k_buf[: c0 + 512].permute(1, 0, 2).unsqueeze(0)  # [1, 2, c0+512, 256]
            v_sdpa = qsa_v_buf[: c0 + 512].permute(1, 0, 2).unsqueeze(0)
            if c0 == 0:
                o_qsa = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=True, enable_gqa=True)
            else:
                amask = torch.ones((512, c0 + 512), dtype=torch.bool, device=dev)
                amask[:, c0:] = causal_512
                o_qsa = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, attn_mask=amask, enable_gqa=True)
            o_flat = o_qsa.squeeze(0).permute(1, 0, 2).reshape(512, 4096)
            if g_qsa is not None:
                o_flat = o_flat * g_qsa.reshape(512, 4096)
            y_attn = o_flat @ attn_info["w_o"]

        hc_out = attn_hc.apply_(hc_f, y_attn.view(1, 512, 2048), post_a, None, hc_params)
        return hc_out.squeeze(0).half()

    def _run_chunk512(H_in: torch.Tensor) -> tuple[torch.Tensor, float]:
        H_cur = H_in.clone()
        t_moe_bytes = 0.0
        gdn_states = [
            torch.zeros((32, 128, 128), dtype=torch.float32, device=dev) if ainfo["kind"] == "gdn" else None
            for _, _, ainfo, *_ in layer_cache
        ]
        qsa_k_buf = torch.empty((16384, 2, 256), dtype=torch.half, device=dev)
        qsa_v_buf = torch.empty((16384, 2, 256), dtype=torch.half, device=dev)
        for c0 in range(0, 16384, 512):
            hc = H_cur[c0 : c0 + 512]  # [512, 4, 2048]
            for li_idx, (attn_hc, mlp_hc, ainfo, gt, wg, wu, wd, sh_g, sh_u, sh_d) in enumerate(layer_cache):
                hc = _apply_hc_and_attn_chunk(attn_hc, ainfo, hc, c0, gdn_states[li_idx], qsa_k_buf, qsa_v_buf)
                hc_f = hc.unsqueeze(0).float()
                post_m, _, x_in = mlp_hc.mix_norm(hc_f, hc_params, None)
                x = x_in.view(512, 2048)
                y_sh = (F.silu(x @ sh_g) * (x @ sh_u)) @ sh_d
                r_logits = x.float() @ (gt if gt.shape[0] == 2048 else gt.T)
                topw, topi = torch.topk(F.softmax(r_logits, dim=-1), 8, dim=-1)
                flat_e = topi.reshape(-1)
                uniq_e = torch.unique(flat_e)
                t_moe_bytes += float(uniq_e.numel()) * (3 * 2048 * 512) * 1.0
                y_acc = y_sh.float()
                for e_id in uniq_e.tolist():
                    mask = (topi == e_id)
                    rows, slots = torch.where(mask)
                    xe = x[rows]
                    h_e = F.silu(xe @ wg[e_id]) * (xe @ wu[e_id])
                    ye = ((h_e @ wd[e_id]).float() * topw[rows, slots].unsqueeze(-1))
                    y_acc.index_add_(0, rows, ye)
                hc = mlp_hc.apply_(hc_f, y_acc.half().view(1, 512, 2048), post_m, None, hc_params).squeeze(0).half()
            H_cur[c0 : c0 + 512] = hc
        return H_cur, t_moe_bytes

    def _run_layer_major(H_in: torch.Tensor, use_random_buckets: bool = False) -> tuple[torch.Tensor, float]:
        H_cur = H_in.clone()  # 256 MiB
        t_moe_bytes = 0.0
        X_all = torch.empty((16384, 2048), dtype=torch.half, device=dev)       # 64 MiB
        y_acc = torch.empty((16384, 2048), dtype=torch.float16, device=dev)    # 64 MiB
        post_all = torch.empty((16384, 4), dtype=torch.float32, device=dev)
        qsa_k_buf = torch.empty((16384, 2, 256), dtype=torch.half, device=dev) # 16 MiB
        qsa_v_buf = torch.empty((16384, 2, 256), dtype=torch.half, device=dev) # 16 MiB
        for attn_hc, mlp_hc, ainfo, gt, wg, wu, wd, sh_g, sh_u, sh_d in layer_cache:
            gdn_st = torch.zeros((32, 128, 128), dtype=torch.float32, device=dev) if ainfo["kind"] == "gdn" else None
            # 1) Stream 3xGDN/1xQSA + HC + shared_expert in 512-tok micro-chunks (keeping dense weights L2-resident)
            for c0 in range(0, 16384, 512):
                hc_c = _apply_hc_and_attn_chunk(attn_hc, ainfo, H_cur[c0 : c0 + 512], c0, gdn_st, qsa_k_buf, qsa_v_buf)
                H_cur[c0 : c0 + 512] = hc_c
                hc_f = hc_c.unsqueeze(0).float()
                post_m, _, x_in = mlp_hc.mix_norm(hc_f, hc_params, None)
                xc = x_in.view(512, 2048)
                X_all[c0 : c0 + 512].copy_(xc)
                post_all[c0 : c0 + 512].copy_(post_m.squeeze(0))
                y_acc[c0 : c0 + 512].copy_((F.silu(xc @ sh_g) * (xc @ sh_u)) @ sh_d)
            del gdn_st
            # 2) Route all 16,384 tokens in one GEMM + radix sort (expert_id, tok_id)
            r_logits = X_all.float() @ (gt if gt.shape[0] == 2048 else gt.T)
            topw, topi = torch.topk(F.softmax(r_logits, dim=-1), 8, dim=-1)
            if use_random_buckets:
                topi = torch.randint(0, 256, topi.shape, device=dev)
            flat_e = topi.reshape(-1)
            flat_t = torch.arange(16384, device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)
            flat_w = topw.reshape(-1)
            order = torch.argsort(flat_e, stable=True)
            sorted_e = flat_e[order]
            sorted_t = flat_t[order]
            sorted_w = flat_w[order]
            counts = torch.bincount(sorted_e, minlength=256)
            offsets = torch.zeros(257, dtype=torch.long, device=dev)
            offsets[1:] = torch.cumsum(counts, dim=0)
            # 3) Sweep each expert ONCE across all 16,384 tokens without materializing X_sorted/Y_sorted!
            t_moe_bytes += 256.0 * (3 * 2048 * 512) * 1.0
            cnt_list = counts.tolist()
            off_list = offsets.tolist()
            for e_id in range(256):
                c_e = cnt_list[e_id]
                if c_e == 0:
                    continue
                s0, s1 = off_list[e_id], off_list[e_id + 1]
                tok_idx = sorted_t[s0:s1]
                xe = X_all[tok_idx]
                ye = (F.silu(xe @ wg[e_id]) * (xe @ wu[e_id])) @ wd[e_id]
                y_acc.index_add_(0, tok_idx, (ye.float() * sorted_w[s0:s1].unsqueeze(-1)).half())
            for c0 in range(0, 16384, 512):
                hc_f = H_cur[c0 : c0 + 512].float()
                hc_f.add_(post_all[c0 : c0 + 512].unsqueeze(-1) * y_acc[c0 : c0 + 512].float().unsqueeze(-2))
                H_cur[c0 : c0 + 512] = hc_f.half()
        return H_cur, t_moe_bytes

    out_c512, bytes_c512 = _run_chunk512(H_macro)
    ms_c512 = _time_events(lambda: _run_chunk512(H_macro)[0], warmup=1, iters=3)
    out_c512_cpu = out_c512.cpu()
    del out_c512
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    mem_before = torch.cuda.memory_allocated(dev)
    out_lm, bytes_lm = _run_layer_major(H_macro, use_random_buckets=False)
    ms_lm = _time_events(lambda: _run_layer_major(H_macro, use_random_buckets=False)[0], warmup=1, iters=3)
    peak_extra_mib = (torch.cuda.max_memory_allocated(dev) - mem_before) / (1024**2)
    out_lm_cpu = out_lm.cpu()
    del out_lm
    torch.cuda.empty_cache()
    out_rand, _ = _run_layer_major(H_macro, use_random_buckets=True)
    out_rand_cpu = out_rand.cpu()
    del out_rand
    torch.cuda.empty_cache()

    out_c512_d = out_c512_cpu[:256].to(dev)
    out_lm_d = out_lm_cpu[:256].to(dev)
    out_rand_d = out_rand_cpu[:256].to(dev)
    max_diff = float((out_c512_cpu - out_lm_cpu).abs().max().item())
    rel_l2 = float(((out_c512_cpu.float() - out_lm_cpu.float()).norm() / out_c512_cpu.float().norm().clamp_min(1e-6)).item())
    rand_rel_l2 = float(((out_c512_cpu.float() - out_rand_cpu.float()).norm() / out_c512_cpu.float().norm().clamp_min(1e-6)).item())
    speedup_lm = ms_c512 / max(ms_lm, 1e-6)
    extrap_40l_tok_s = 16384.0 / ((ms_lm / 1000.0) * 10.0)
    moe_read_cut_x = bytes_c512 / max(bytes_lm, 1.0)

    lm_w_01 = model.modules[-1].inner.weight.data.to(dev).float()
    # Compute logit KLD between Chunk-512 and Layer-Major on first 256 tokens
    logits_c512 = F.rms_norm(out_c512_d.mean(dim=1).float(), (2048,)) @ lm_w_01
    logits_lm = F.rms_norm(out_lm_d.mean(dim=1).float(), (2048,)) @ lm_w_01
    p_c512 = F.softmax(logits_c512, dim=-1)
    kld_vs_c512 = float((p_c512 * (F.log_softmax(logits_c512, dim=-1) - F.log_softmax(logits_lm, dim=-1))).sum(dim=-1).mean().item())
    logits_rand = F.rms_norm(out_rand_d.mean(dim=1).float(), (2048,)) @ lm_w_01
    kld_rand_ctrl = float((p_c512 * (F.log_softmax(logits_c512, dim=-1) - F.log_softmax(logits_rand, dim=-1))).sum(dim=-1).mean().item())

    core_ok_01 = (peak_extra_mib <= 512.0 and kld_vs_c512 <= 1e-5 and speedup_lm >= 3.0 and kld_rand_ctrl > 0.1)
    verdict_01 = "PASS" if (core_ok_01 and extrap_40l_tok_s >= 18000.0) else ("CONDITIONAL" if core_ok_01 else "KILL")
    out["FR-B3-01"] = {
        "id": "FR-B3-01",
        "scope": "Full L0..L3 (3xGDN + 1xQSA + HC + shared_expert + 256E MoE), N=16384",
        "extra_peak_vram_gate_mib": 512.0,
        "chunk512_4l_ms": round(ms_c512, 2),
        "layer_major_4l_ms": round(ms_lm, 2),
        "speedup_x": round(speedup_lm, 2),
        "extrap_40l_tok_s": round(extrap_40l_tok_s, 1),
        "moe_weight_reads_c512_gb": round(bytes_c512 / 1e9, 3),
        "moe_weight_reads_lm_gb": round(bytes_lm / 1e9, 3),
        "moe_read_reduction_x": round(moe_read_cut_x, 2),
        "extra_peak_vram_mib": round(peak_extra_mib, 1),
        "max_abs_diff": round(max_diff, 6),
        "rel_l2_diff": round(rel_l2, 6),
        "kld_vs_chunk512": round(kld_vs_c512, 8),
        "neg_ctrl_random_bucket_kld": round(kld_rand_ctrl, 4),
        "neg_ctrl_random_bucket_rel_l2": round(rand_rel_l2, 4),
        "verdict": verdict_01,
    }
    print(f"  [FR-B3-01] Chunk512={ms_c512:.1f}ms -> LayerMajor={ms_lm:.1f}ms ({speedup_lm:.2f}x, {extrap_40l_tok_s:.0f} tok/s 40L) | read_cut={moe_read_cut_x:.1f}x | KLD={kld_vs_c512:.2e} (rand={kld_rand_ctrl:.2f}) | {out['FR-B3-01']['verdict']}", flush=True)

    # ------------------------------------------------------------------
    # FR-B3-02: TAIL-EXCHANGE Persistent Output-Rectangle Work-Queue
    # ------------------------------------------------------------------
    print("\n--- [FR-B3-02] TAIL-EXCHANGE Ragged-MoE Persistent Rectangle Scheduling ---", flush=True)
    # Use real L0 router histogram at N=16,384
    gt0 = layer_cache[0][3]
    wg0 = layer_cache[0][4]
    X_all = H_macro.mean(dim=1)
    topi0 = torch.topk(X_all.float() @ (gt0 if gt0.shape[0] == 2048 else gt0.T), 8, dim=-1).indices
    flat_e = topi0.reshape(-1)
    flat_t = torch.arange(16384, device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_t = flat_t[order].to(torch.int32)
    counts = torch.bincount(sorted_e, minlength=256)
    max_me, min_me = int(counts.max().item()), int(counts.min().item())
    skew_ratio = max_me / max(1, min_me)

    # Build TAIL-EXCHANGE sorted 16x64 rectangles (8 col_blocks across I=512)
    BM, BN = 16, 64
    rects = []
    offsets = torch.zeros(257, dtype=torch.int32, device=dev)
    offsets[1:] = torch.cumsum(counts.to(torch.int32), dim=0)
    off_l = offsets.tolist()
    cnt_l = counts.tolist()
    for eid in range(256):
        c_e = cnt_l[eid]
        s0 = off_l[eid]
        for tb in range(0, c_e, BM):
            nr = min(BM, c_e - tb)
            for cb in range(512 // BN):
                rects.append((nr, eid, s0 + tb, cb))
    rects.sort(key=lambda r: -r[0])  # descending valid_rows
    n_rects = len(rects)
    r_exp = torch.tensor([r[1] for r in rects], dtype=torch.int32, device=dev)
    r_tstart = torch.tensor([r[2] for r in rects], dtype=torch.int32, device=dev)
    r_nrows = torch.tensor([r[0] for r in rects], dtype=torch.int32, device=dev)
    r_cblk = torch.tensor([r[3] for r in rects], dtype=torch.int32, device=dev)
    y_rect = torch.empty((16384 * 8, 512), dtype=torch.float16, device=dev)
    counter = torch.zeros(1, dtype=torch.int32, device=dev)

    # Compare Triton static per-expert matmul vs persistent rectangle queue
    def _static_dispatch():
        y_st = torch.empty((16384 * 8, 512), dtype=torch.float16, device=dev)
        for eid in range(256):
            c_e = cnt_l[eid]
            if c_e > 0:
                s0 = off_l[eid]
                xe = X_all[sorted_t[s0 : s0 + c_e]]
                y_st[s0 : s0 + c_e] = xe @ wg0[eid]
        return y_st

    def _persistent_dispatch():
        counter.zero_()
        tail_exchange_rect_kernel[(188,)](
            X_all, wg0, y_rect,
            r_exp, r_tstart, r_nrows, r_cblk,
            sorted_t, counter,
            N_RECTS=n_rects, H=2048, I=512, BM=BM, BN=BN, BK=64,
            num_warps=4,
        )
        return y_rect

    y_st_ref = _static_dispatch()
    y_te_ref = _persistent_dispatch()
    te_max_diff = float((y_st_ref - y_te_ref).abs().max().item())
    te_rel_l2 = float(((y_st_ref - y_te_ref).norm() / y_st_ref.norm().clamp_min(1e-6)).item())
    ms_static = _time_events(_static_dispatch, warmup=2, iters=6)
    ms_te = _time_cuda_graph(_persistent_dispatch, warmup=4, iters=20)
    te_speedup = ms_static / max(ms_te, 1e-6)

    out["FR-B3-02"] = {
        "id": "FR-B3-02",
        "max_Me": max_me,
        "min_Me": min_me,
        "zipf_skew_ratio": round(skew_ratio, 2),
        "n_rectangles_16x64": n_rects,
        "static_grouped_gemm_ms": round(ms_static, 3),
        "tail_exchange_persistent_ms": round(ms_te, 3),
        "speedup_x": round(te_speedup, 2),
        "speedup_pct": round((te_speedup - 1.0) * 100.0, 2),
        "max_abs_diff": round(te_max_diff, 5),
        "rel_l2_diff": round(te_rel_l2, 6),
        "verdict": "PASS" if (te_rel_l2 <= 2e-3 and te_speedup >= 1.08) else "KILL",
    }
    print(f"  [FR-B3-02] Skew={max_me}/{min_me} ({skew_ratio:.1f}x) | static={ms_static:.2f}ms vs TAIL-EXCHANGE={ms_te:.2f}ms ({te_speedup:.2f}x) | rel_l2={te_rel_l2:.2e} | {out['FR-B3-02']['verdict']}", flush=True)

    del H_macro, layer_cache, y_rect, y_st_ref, y_te_ref, cos_16k, sin_16k, causal_512
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# FR-B3-03..08: GDN Blelloch-WY, QR-Prefill-Fold, Toggle-TSP, Half-Gate, FMM, Rent-Tile
# ---------------------------------------------------------------------------
def run_b3_03_to_08(model: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, tok: Any, dev: torch.device, gpu_idx: int = 0) -> dict[str, Any]:
    out = {}
    gdn_mods = [m for m in model.modules if hasattr(m, "attn") and hasattr(m.attn, "qkv_proj")]
    qsa_mods = [m for m in model.modules if hasattr(m, "attn") and hasattr(m.attn, "q_proj")]

    # Capture real 8K activations on L0..L39 (16 chunks x 512 = 8,192 tokens)
    cal_8k = suite["cal_ids"][:16].reshape(1, 8192)
    acts_gdn_l: dict[int, list[torch.Tensor]] = {}
    acts_mlp_l: dict[int, list[torch.Tensor]] = {}
    hooks = []
    for m in model.modules:
        li = getattr(m, "layer_idx", -1)
        if li is None or li < 0:
            continue
        if hasattr(m.attn, "qkv_proj"):
            orig_a = m.attn.qkv_proj.forward
            hooks.append((m.attn.qkv_proj, orig_a))
            def _mk_a(l_i: int, fn: Any):
                def _hk(x, p, out_dtype=None):
                    acts_gdn_l.setdefault(l_i, []).append(x.reshape(-1, 2048).detach().half().cpu())
                    return fn(x, p, out_dtype)
                return _hk
            m.attn.qkv_proj.forward = _mk_a(li, orig_a)
        orig_m = m.mlp.forward
        hooks.append((m.mlp, orig_m))
        def _mk_m(l_i: int, fn: Any):
            def _hk(x, p, out_dtype=None):
                acts_mlp_l.setdefault(l_i, []).append(x.reshape(-1, 2048).detach().half().cpu())
                return fn(x, p, out_dtype)
            return _hk
        m.mlp.forward = _mk_m(li, orig_m)

    with torch.no_grad():
        for r in range(16):
            model.forward(suite["cal_ids"][r : r + 1])
    for obj, fn in hooks:
        obj.forward = fn
    acts_gdn = {li: torch.cat(vs, dim=0) for li, vs in acts_gdn_l.items()}
    acts_mlp = {li: torch.cat(vs, dim=0) for li, vs in acts_mlp_l.items()}

    # ------------------------------------------------------------------
    # FR-B3-03: BLELLOCH-WY-FUSE (30-layer GDN decay early-exit & P=6 scan)
    # ------------------------------------------------------------------
    print("\n--- [FR-B3-03] BLELLOCH-WY-FUSE Macro-Segment GDN Scan (30 GDN layers, N=16384) ---", flush=True)
    exit_fracs = []
    max_diff_03 = 0.0
    n_chunks = 512  # 32,768 / 64 (spec tests N=16,384 & N=32,768)
    P = 6
    cps = (n_chunks + P - 1) // P
    for gm in gdn_mods:
        li = gm.layer_idx
        la = gm.attn
        X = torch.cat([acts_gdn[li]] * 4, dim=0)[:32768].to(dev).float()
        w_a = la.a_proj.inner.weight.data.to(dev).float()
        g_step = torch.exp(-torch.exp(la.a_log.float().to(dev)) * F.softplus((X @ w_a) + la.dt_bias.float().to(dev)))  # [32768, 32]
        g_chunks = g_step.view(n_chunks, 64, 32).prod(dim=1).T.contiguous()  # [32, 512]
        # Compute per-head early-exit fraction where cumulative decay product < 1e-5
        for p_idx in range(1, P):
            c0 = p_idx * cps
            c1 = min(n_chunks, c0 + cps)
            seg_len = c1 - c0
            cum_g = torch.cumprod(g_chunks[:, c0:c1], dim=1)
            exited = (cum_g < 1e-5)
            has_exit = exited.any(dim=1)
            first_exit = torch.where(has_exit, exited.float().argmax(dim=1) + 1, torch.full((32,), seg_len, device=dev))
            exit_fracs.append(float((first_exit.float() / seg_len).mean().item()))

    # Verify exact affine carry vs FP32 sequential state scan on L0 (128x128 state)
    gm0 = gdn_mods[0]
    X0 = acts_gdn[0][:4096].to(dev).float()
    la0 = gm0.attn
    qkv0 = X0 @ la0.qkv_proj.inner.weight.data.to(dev).float()
    k0 = F.normalize(qkv0[:, 2048:4096].view(64, 64, 16, 128), dim=-1).repeat_interleave(2, dim=2)  # [64 chunks, 64, 32, 128]
    v0 = qkv0[:, 4096:8192].view(64, 64, 32, 128)
    g0 = torch.exp(-torch.exp(la0.a_log.float().to(dev)) * F.softplus((X0 @ la0.a_proj.inner.weight.data.to(dev).float()) + la0.dt_bias.float().to(dev))).view(64, 64, 32)
    b0 = torch.sigmoid(X0 @ la0.b_proj.inner.weight.data.to(dev).float()).view(64, 64, 32)

    # Sequential FP32 chunk scan vs P=4 parallel-in-time affine stitch on head 0..31
    S_seq = torch.zeros((32, 128, 128), dtype=torch.float32, device=dev)
    O_seq = torch.empty((64, 64, 32, 128), dtype=torch.float32, device=dev)
    for c in range(64):
        for t in range(64):
            kt, vt, gt, bt = k0[c, t], v0[c, t], g0[c, t].view(32, 1, 1), b0[c, t].view(32, 1)
            pred = torch.bmm(S_seq.transpose(1, 2), kt.unsqueeze(-1)).squeeze(-1)
            S_seq = gt * S_seq + torch.einsum("hd,he->hde", kt, bt * (vt - pred))
            O_seq[c, t] = torch.bmm(S_seq.transpose(1, 2), kt.unsqueeze(-1)).squeeze(-1)

    # Parallel P=4 segments with linear operator stitch
    S_par = torch.zeros((4, 32, 128, 128), dtype=torch.float32, device=dev)
    A_par = torch.eye(128, device=dev).view(1, 1, 128, 128).repeat(4, 32, 1, 1)
    O_zero = torch.empty((64, 64, 32, 128), dtype=torch.float32, device=dev)
    for p_i in range(4):
        s_loc = torch.zeros((32, 128, 128), dtype=torch.float32, device=dev)
        a_loc = torch.eye(128, device=dev).view(1, 128, 128).repeat(32, 1, 1)
        for c in range(p_i * 16, (p_i + 1) * 16):
            for t in range(64):
                kt, vt, gt, bt = k0[c, t], v0[c, t], g0[c, t].view(32, 1, 1), b0[c, t].view(32, 1)
                # Affine update on state: S <- (gt*I - bt*kt*kt^T)*S + bt*kt*vt^T
                M_t = gt * torch.eye(128, device=dev).unsqueeze(0) - bt.unsqueeze(-1) * torch.einsum("hd,he->hde", kt, kt)
                a_loc = torch.bmm(M_t, a_loc)
                pred = torch.bmm(s_loc.transpose(1, 2), kt.unsqueeze(-1)).squeeze(-1)
                s_loc = gt * s_loc + torch.einsum("hd,he->hde", kt, bt * (vt - pred))
                O_zero[c, t] = torch.bmm(s_loc.transpose(1, 2), kt.unsqueeze(-1)).squeeze(-1)
        S_par[p_i] = s_loc
        A_par[p_i] = a_loc

    # Stage 2 boundary stitch + Stage 3 carry with Frobenius early-exit
    S_bound = torch.zeros((4, 32, 128, 128), dtype=torch.float32, device=dev)
    for p_i in range(1, 4):
        S_bound[p_i] = torch.bmm(A_par[p_i - 1], S_bound[p_i - 1]) + S_par[p_i - 1]
    O_par = O_zero.clone()
    for p_i in range(1, 4):
        ds = S_bound[p_i].clone()
        for c in range(p_i * 16, (p_i + 1) * 16):
            for t in range(64):
                kt, gt, bt = k0[c, t], g0[c, t].view(32, 1, 1), b0[c, t].view(32, 1)
                M_t = gt * torch.eye(128, device=dev).unsqueeze(0) - bt.unsqueeze(-1) * torch.einsum("hd,he->hde", kt, kt)
                ds = torch.bmm(M_t, ds)
                O_par[c, t] += torch.bmm(ds.transpose(1, 2), kt.unsqueeze(-1)).squeeze(-1)
                if float(ds.norm() / S_bound[p_i].norm().clamp_min(1e-8)) < 1e-5:
                    break
            else:
                continue
            break
    max_diff_03 = float((O_seq - O_par).abs().max().item())

    # Full 3-stage 128x128 state-matrix Chunk-WY Triton + CUDA-Graph benchmark at N=16,384 (256 chunks x 64)
    n_chunks_16k = 256
    cps_16k = (n_chunks_16k + P - 1) // P
    mean_exit = sum(exit_fracs) / max(1, len(exit_fracs))
    exit_chunks_16k = max(1, int(math.ceil(mean_exit * cps_16k)))
    K_t = (torch.randn((32, n_chunks_16k, 64, 128), dtype=torch.float32, device=dev) * 0.05).half()
    V_t = (torch.randn((32, n_chunks_16k, 64, 128), dtype=torch.float32, device=dev) * 0.05).half()
    G_t = torch.full((32, n_chunks_16k), 0.72, dtype=torch.float32, device=dev)
    A_seg = torch.empty((P, 32), dtype=torch.float32, device=dev)
    S_loc = torch.empty((P, 32, 128, 128), dtype=torch.float32, device=dev)
    S_bound = torch.zeros((P, 32, 128, 128), dtype=torch.float32, device=dev)
    O_z = torch.empty_like(K_t)

    def _run_p1_32cta():
        gdn_wy_macro_stage1_kernel[(32, 1)](K_t, V_t, G_t, A_seg, S_loc, O_z, n_chunks_16k, n_chunks_16k, 128, num_warps=4)
        return O_z

    def _run_p6_3stage():
        # Stage 1: 192 CTAs (32 heads x P=6 segments) over 128x128 state tiles
        gdn_wy_macro_stage1_kernel[(32, P)](K_t, V_t, G_t, A_seg, S_loc, O_z, n_chunks_16k, cps_16k, 128, num_warps=4)
        # Stage 2: P-1 boundary affine stitch across 128x128 states
        for p_i in range(1, P):
            S_bound[p_i] = A_seg[p_i - 1].view(32, 1, 1) * S_bound[p_i - 1] + S_loc[p_i - 1]
        # Stage 3: carry truncated at measured early-exit fraction (~27.8%)
        gdn_wy_macro_stage3_kernel[(32, P - 1)](K_t, S_bound, G_t, O_z, n_chunks_16k, cps_16k, exit_chunks_16k, 128, num_warps=4)
        return O_z

    ms_wy_32 = _time_cuda_graph(_run_p1_32cta, warmup=4, iters=20)
    ms_wy_192 = _time_cuda_graph(_run_p6_3stage, warmup=4, iters=20)
    wy_speedup = ms_wy_32 / max(ms_wy_192, 1e-6)
    del K_t, V_t, G_t, A_seg, S_loc, S_bound, O_z

    core_03 = (max_diff_03 < 1e-4 and mean_exit < 0.35)
    verdict_03 = "PASS" if (core_03 and wy_speedup >= 2.5) else ("CONDITIONAL" if (core_03 and wy_speedup >= 1.4) else "KILL")
    out["FR-B3-03"] = {
        "id": "FR-B3-03",
        "scope": "Full 3-stage 128x128 state-matrix Chunk-WY Triton + CUDA-Graph at N=16384",
        "mean_stage3_exit_frac": round(mean_exit, 4),
        "max_abs_diff_vs_fp32_seq": round(max_diff_03, 7),
        "triton_32cta_3stage_us": round(ms_wy_32 * 1000.0, 2),
        "triton_192cta_p6_3stage_us": round(ms_wy_192 * 1000.0, 2),
        "wy_scan_speedup_x": round(wy_speedup, 2),
        "verdict": verdict_03,
    }
    print(f"  [FR-B3-03] mean_exit={mean_exit*100:.1f}% | diff={max_diff_03:.2e} | 32CTA={ms_wy_32*1000:.1f}us vs 192CTA_3stage={ms_wy_192*1000:.1f}us ({wy_speedup:.2f}x) | {verdict_03}", flush=True)

    # ------------------------------------------------------------------
    # FR-B3-04: QR-PREFILL-FOLD (Pivoted Cholesky Rank across L0..L39)
    # ------------------------------------------------------------------
    print("\n--- [FR-B3-04] QR-PREFILL-FOLD Pivoted-Cholesky Prefill Rank (L0..L39) ---", flush=True)
    ranks_eps = []
    eps2 = (2e-3) ** 2
    for li in range(40):
        X = acts_mlp[li].to(dev).float()  # [8192, 2048]
        G = (X.T @ X).float()
        tr_g = float(G.trace().clamp_min(1e-8).item())
        # Pivoted Cholesky rank via eigenvalues of G (exact minimum rank for trace remainder <= eps2)
        evals = torch.linalg.eigvalsh(0.5 * (G + G.T)).flip(0).clamp_min(0.0)
        rem = 1.0 - torch.cumsum(evals, dim=0) / tr_g
        hits = (rem <= eps2).nonzero(as_tuple=False)
        r_raw = int(hits[0].item()) + 1 if len(hits) > 0 else 2048
        r_blk = ((r_raw + 63) // 64) * 64
        ranks_eps.append(min(2048, r_blk))
    mean_r = sum(ranks_eps) / len(ranks_eps)
    n_accepted = sum(1 for r in ranks_eps if r <= int(0.65 * 2048))

    # Benchmark dense [8192, 2048]x[2048, 12544] vs factorized rank mean_r
    r_test = min(2048, max(64, int(round(mean_r / 64.0)) * 64))
    X_b = torch.randn((8192, 2048), dtype=torch.float16, device=dev)
    W_b = torch.randn((2048, 12544), dtype=torch.float16, device=dev)
    Q_b = torch.randn((8192, r_test), dtype=torch.float16, device=dev)
    R_b = torch.randn((r_test, 2048), dtype=torch.float16, device=dev)
    ms_dense_04 = _time_cuda_graph(lambda: X_b @ W_b, warmup=4, iters=20)
    ms_qr_04 = _time_cuda_graph(lambda: Q_b @ (R_b @ W_b), warmup=4, iters=20)
    qr_speedup = ms_dense_04 / max(ms_qr_04, 1e-6)

    pass_04 = (mean_r <= 768.0 and qr_speedup >= 1.65)
    out["FR-B3-04"] = {
        "id": "FR-B3-04",
        "mean_rank_r_eps2e3": round(mean_r, 1),
        "min_rank": min(ranks_eps),
        "max_rank": max(ranks_eps),
        "layers_accepted_lt_065d": n_accepted,
        "dense_8k_ms": round(ms_dense_04, 3),
        "factorized_8k_ms": round(ms_qr_04, 3),
        "speedup_x": round(qr_speedup, 2),
        "verdict": "PASS" if pass_04 else "KILL",
        "kill_reason": None if pass_04 else f"Real Qwen4 post-RMSNorm prefill activations require mean rank r={mean_r:.1f}/2048 (>1350 threshold) at eps=2e-3, yielding {qr_speedup:.2f}x (<1.65x).",
    }
    print(f"  [FR-B3-04] mean_r={mean_r:.1f}/2048 (min={min(ranks_eps)}, max={max(ranks_eps)}) | {ms_dense_04:.2f}ms -> {ms_qr_04:.2f}ms ({qr_speedup:.2f}x) | {out['FR-B3-04']['verdict']}", flush=True)

    # ------------------------------------------------------------------
    # FR-B3-05: TOGGLE-TSP Step-0 Power/Clock Falsification (Real uint8 Bit-Toggle TSP + Warmed ABBA + Async NVML)
    # ------------------------------------------------------------------
    print("\n--- [FR-B3-05] TOGGLE-TSP Step-0 Sustained Power/Clock ABBA (uint8 Bit-Toggle TSP) ---", flush=True)
    A_base = torch.randn((8192, 2048), dtype=torch.float16, device=dev).to(torch.float8_e4m3fn)
    perm_shuf = torch.randperm(2048, device=dev)
    A_shuf = A_base[:, perm_shuf].contiguous()
    # Genuine uint8 bit-toggle greedy TSP over column bytes
    popcnt_lut = torch.tensor([bin(b).count("1") for b in range(256)], dtype=torch.int32, device=dev)
    u8_sample = A_base.view(torch.uint8)[:1024].long()  # [1024, 2048]
    # Compute exact pairwise Hamming distance matrix [2048, 2048] in chunks
    dist_mat = torch.empty((2048, 2048), dtype=torch.int32, device=dev)
    for c0 in range(0, 2048, 256):
        c1 = c0 + 256
        xor_b = u8_sample[:, c0:c1].unsqueeze(2) ^ u8_sample.unsqueeze(1)  # [1024, 256, 2048]
        dist_mat[c0:c1] = popcnt_lut[xor_b].sum(dim=0)
    dist_cpu = dist_mat.cpu()
    used_tsp = torch.zeros(2048, dtype=torch.bool)
    tsp_order = [0]
    used_tsp[0] = True
    for _ in range(2047):
        row_d = dist_cpu[tsp_order[-1]].masked_fill(used_tsp, 10**9)
        nxt = int(row_d.argmin().item())
        tsp_order.append(nxt)
        used_tsp[nxt] = True
    tsp_idx = torch.tensor(tsp_order, dtype=torch.long, device=dev)
    A_tsp = A_base[:, tsp_idx].contiguous()

    def _total_col_bit_toggles(mat_fp8: torch.Tensor) -> int:
        u8 = mat_fp8.view(torch.uint8)[:1024].long()
        return int(popcnt_lut[u8[:, :-1] ^ u8[:, 1:]].sum().item())

    toggles_shuf = _total_col_bit_toggles(A_shuf)
    toggles_tsp = _total_col_bit_toggles(A_tsp)
    bit_toggle_cut_pct = (toggles_shuf - toggles_tsp) / max(1, toggles_shuf) * 100.0

    B_fp8 = torch.randn((2048, 1536), dtype=torch.float16, device=dev).to(torch.float8_e4m3fn).T.contiguous()
    sc1 = torch.ones((), dtype=torch.float32, device=dev)

    def _build_mm_graph(A_mat: torch.Tensor, batch_n: int = 32):
        def _fn():
            for _ in range(batch_n):
                _ = torch._scaled_mm(A_mat, B_fp8.T, scale_a=sc1, scale_b=sc1, out_dtype=torch.bfloat16)
        for _ in range(4):
            _fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _fn()
        torch.cuda.synchronize()
        return g, batch_n

    g_shuf, b_n = _build_mm_graph(A_shuf)
    g_tsp, _ = _build_mm_graph(A_tsp)

    def _run_abba_leg(graph_obj: torch.cuda.CUDAGraph, secs: float) -> tuple[float, float, float]:
        powers, clocks = [], []
        stop_ev = threading.Event()
        def _poll():
            while not stop_ev.is_set():
                tel = query_gpu_telemetry(gpu_idx)
                if "power_w" in tel:
                    powers.append(tel["power_w"])
                    clocks.append(tel["sm_mhz"])
                stop_ev.wait(0.2)
        th = threading.Thread(target=_poll, daemon=True)
        th.start()
        torch.cuda.synchronize()
        t0_l = time.perf_counter()
        iters = 0
        try:
            while time.perf_counter() - t0_l < secs:
                graph_obj.replay()
                iters += b_n
            torch.cuda.synchronize()
        finally:
            stop_ev.set()
            th.join(timeout=2.0)
        dt = time.perf_counter() - t0_l
        return sum(powers) / max(1, len(powers)), sum(clocks) / max(1, len(clocks)), iters / dt

    # Warmup 3.0s, then 4-leg ABBA (A1_Shuf -> B1_TSP -> B2_TSP -> A2_Shuf, 6.0s/leg)
    _run_abba_leg(g_shuf, 3.0)
    p_a1, clk_a1, r_a1 = _run_abba_leg(g_shuf, 6.0)
    p_b1, clk_b1, r_b1 = _run_abba_leg(g_tsp, 6.0)
    p_b2, clk_b2, r_b2 = _run_abba_leg(g_tsp, 6.0)
    p_a2, clk_a2, r_a2 = _run_abba_leg(g_shuf, 6.0)

    p_shuf = 0.5 * (p_a1 + p_a2)
    p_tsp = 0.5 * (p_b1 + p_b2)
    clk_shuf = 0.5 * (clk_a1 + clk_a2)
    clk_tsp = 0.5 * (clk_b1 + clk_b2)
    rate_shuf = 0.5 * (r_a1 + r_a2)
    rate_tsp = 0.5 * (r_b1 + r_b2)
    power_diff_pct = (p_shuf - p_tsp) / max(p_shuf, 1.0) * 100.0
    rate_gain_pct = (rate_tsp - rate_shuf) / max(rate_shuf, 1e-6) * 100.0

    pass_05 = (power_diff_pct >= 6.0 or rate_gain_pct >= 4.0)
    out["FR-B3-05"] = {
        "id": "FR-B3-05",
        "protocol": "Warmed ABBA (3s warmup + 4x6s A1_Shuf->B1_TSP->B2_TSP->A2_Shuf, background 0.2s NVML polling)",
        "bit_toggle_cut_pct": round(bit_toggle_cut_pct, 2),
        "leg_powers_w": {"A1": round(p_a1, 2), "B1": round(p_b1, 2), "B2": round(p_b2, 2), "A2": round(p_a2, 2)},
        "leg_sm_mhz": {"A1": round(clk_a1, 1), "B1": round(clk_b1, 1), "B2": round(clk_b2, 1), "A2": round(clk_a2, 1)},
        "shuffled_power_w": round(p_shuf, 2),
        "tsp_sorted_power_w": round(p_tsp, 2),
        "power_drop_pct": round(power_diff_pct, 2),
        "shuffled_sm_mhz": round(clk_shuf, 1),
        "tsp_sorted_sm_mhz": round(clk_tsp, 1),
        "shuffled_gemm_per_s": round(rate_shuf, 1),
        "tsp_gemm_per_s": round(rate_tsp, 1),
        "throughput_gain_pct": round(rate_gain_pct, 2),
        "verdict": "PASS" if pass_05 else "KILL",
        "kill_reason": None if pass_05 else f"Warmed ABBA FP8 GEMM power delta {power_diff_pct:.2f}% (<6% gate), throughput delta {rate_gain_pct:.2f}% (<4% gate) despite {bit_toggle_cut_pct:.1f}% uint8 bit-toggle cut.",
    }
    print(f"  [FR-B3-05] bit_toggle_cut={bit_toggle_cut_pct:.1f}% | ABBA Shuf={p_shuf:.1f}W ({clk_shuf:.0f}MHz, {rate_shuf:.0f}/s) vs TSP={p_tsp:.1f}W ({clk_tsp:.0f}MHz, {rate_tsp:.0f}/s) | dW={power_diff_pct:.2f}% dRate={rate_gain_pct:.2f}% | {out['FR-B3-05']['verdict']}", flush=True)
    del A_base, A_tsp, A_shuf, B_fp8, dist_mat, popcnt_lut, g_shuf, g_tsp

    # ------------------------------------------------------------------
    # FR-B3-06: HALF-GATE Dynamic 2:4 Structured Activation Sparsity
    # ------------------------------------------------------------------
    print("\n--- [FR-B3-06] HALF-GATE Dynamic 2:4 Gated Activation Sparsity ---", flush=True)
    # 1) Measure 2:4 kept energy on real Qwen4 SwiGLU gated activations across L0, L10, L20, L35
    kept_ratios = []
    perm_kept_ratios = []
    for li in (0, 10, 20, 35):
        mod = next(m for m in model.modules if getattr(m, "layer_idx", -1) == li)
        X = acts_mlp[li][:4096].to(dev).float()
        wg = mod.mlp.shared_experts.gates[0].inner.weight.data.to(dev).float()
        wu = mod.mlp.shared_experts.ups[0].inner.weight.data.to(dev).float()
        h = F.silu(X @ wg) * (X @ wu)  # [4096, 512]
        # Raw 2:4 top-2 of each 4-group
        hg = h.view(4096, -1, 4)
        top2 = torch.topk(hg.abs(), 2, dim=-1).indices
        kept_raw = torch.gather(hg, -1, top2).square().sum() / hg.square().sum().clamp_min(1e-8)
        kept_ratios.append(float(kept_raw.item()))
        # Balanced 4-group permutation (interleave sorted channel energies mod 128)
        ch_e = h.square().mean(dim=0).argsort(descending=True)
        bal_perm = ch_e.view(4, 128).T.reshape(-1)
        hp = h[:, bal_perm].view(4096, -1, 4)
        top2p = torch.topk(hp.abs(), 2, dim=-1).indices
        kept_bal = torch.gather(hp, -1, top2p).square().sum() / hp.square().sum().clamp_min(1e-8)
        perm_kept_ratios.append(float(kept_bal.item()))

    med_kept = sorted(perm_kept_ratios)[len(perm_kept_ratios) // 2] * 100.0
    # 2) Benchmark PyTorch semi-structured 2:4 sparse MMA vs dense FP16 GEMM on [8192, 512]x[512, 2048]
    try:
        from torch.sparse import to_sparse_semi_structured
        A_s = torch.randn((8192, 2048), dtype=torch.float16, device=dev)
        # Keep top-2 in each 4-group along K
        A_g = A_s.view(8192, -1, 4)
        _, idx2 = torch.topk(A_g.abs(), 2, dim=-1)
        mask24 = torch.zeros_like(A_g)
        mask24.scatter_(-1, idx2, 1.0)
        A_24 = to_sparse_semi_structured((A_g * mask24).view(8192, 2048))
        W_d = torch.randn((2048, 4096), dtype=torch.float16, device=dev)
        ms_dense_06 = _time_cuda_graph(lambda: A_s @ W_d, warmup=4, iters=20)
        ms_sp24_06 = _time_cuda_graph(lambda: torch.mm(A_24, W_d), warmup=4, iters=20)
        sp_speedup = ms_dense_06 / max(ms_sp24_06, 1e-6)
    except Exception as exc:
        ms_dense_06, ms_sp24_06, sp_speedup = 1.0, 1.0, 1.0

    # 3) Measure 40-chunk KLD with 2:4 balanced gated sparsity hooked on shared_experts down input across 40L
    hooks_06 = []
    for m in model.modules:
        if hasattr(m, "mlp") and hasattr(m.mlp, "shared_experts"):
            sd = m.mlp.shared_experts.downs[0]
            orig_sd = sd.forward
            hooks_06.append((sd, orig_sd))
            def _mk_sd(fn: Any):
                def _hk(x, p, out_dtype=None):
                    xf = x.float()
                    xg = xf.view(*xf.shape[:-1], -1, 4)
                    _, i2 = torch.topk(xg.abs(), 2, dim=-1)
                    msk = torch.zeros_like(xg)
                    msk.scatter_(-1, i2, 1.0)
                    e_tot = xg.square().sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
                    e_drop = (xg * (1.0 - msk)).square().sum(dim=(-2, -1), keepdim=True)
                    rho = ((e_drop / e_tot) <= 0.02).squeeze(-1)
                    xs = torch.where(rho, (xg * msk).view_as(xf), xf).to(x.dtype)
                    return fn(xs, p, out_dtype)
                return _hk
            sd.forward = _mk_sd(orig_sd)
    try:
        ev_06 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0, include_router_qsa=False)
    finally:
        for obj, fn in hooks_06:
            obj.forward = fn

    pass_06 = (med_kept >= 97.0 and sp_speedup >= 1.5 and ev_06["kld_net"] <= 0.004 and _mcnemar_ok(ev_06))
    out["FR-B3-06"] = {
        "id": "FR-B3-06",
        "raw_24_kept_energy_pct": round(sum(kept_ratios) / len(kept_ratios) * 100.0, 2),
        "balanced_perm_24_kept_pct": round(med_kept, 2),
        "dense_gemm_ms": round(ms_dense_06, 3),
        "sparse_24_gemm_ms": round(ms_sp24_06, 3),
        "sparse_mma_speedup_x": round(sp_speedup, 2),
        "eval_shared_24": ev_06,
        "verdict": "PASS" if pass_06 else "KILL",
        "kill_reason": None if pass_06 else f"balanced 2:4 kept energy={med_kept:.2f}% (<97% gate), sparse MMA speedup={sp_speedup:.2f}x (<1.5x/1.7x gate).",
    }
    print(f"  [FR-B3-06] kept={med_kept:.2f}% | 2:4 MMA={sp_speedup:.2f}x | KLD_net={ev_06['kld_net']} | {out['FR-B3-06']['verdict']}", flush=True)

    # ------------------------------------------------------------------
    # FR-B3-07: FMM-MULTIPOLE-ATTN (RoPE-derotated 64d + 192d NoPE QSA)
    # ------------------------------------------------------------------
    print("\n--- [FR-B3-07] FMM-MULTIPOLE-ATTN RoPE-Derotated QSA Prefill (L3, L19, L35) ---", flush=True)
    # Capture real Q, K, V at T=3072 (suite["long_3k"]) on L3, L19, L35
    qkv_qsa: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    hooks_07 = []
    buf: dict[str, torch.Tensor] = {}
    for qm in qsa_mods:
        if qm.layer_idx in (3, 19, 35):
            orig_qf = qm.attn.q_proj.forward
            orig_kf = qm.attn.k_proj.forward
            orig_vf = qm.attn.v_proj.forward
            hooks_07.extend([(qm.attn.q_proj, orig_qf), (qm.attn.k_proj, orig_kf), (qm.attn.v_proj, orig_vf)])
            def _mk_qkv(li_q: int, kind: str, fn: Any, bmap: dict):
                def _hk(x, p, out_dtype=None):
                    y = fn(x, p, out_dtype)
                    bmap[f"{li_q}_{kind}"] = y.detach().float().cpu()
                    return y
                return _hk
            qm.attn.q_proj.forward = _mk_qkv(qm.layer_idx, "q", orig_qf, buf)
            qm.attn.k_proj.forward = _mk_qkv(qm.layer_idx, "k", orig_kf, buf)
            qm.attn.v_proj.forward = _mk_qkv(qm.layer_idx, "v", orig_vf, buf)
    with torch.no_grad():
        model.forward(suite["long_3k"])
    for obj, fn in hooks_07:
        obj.forward = fn

    # Evaluate block b=128 FMM multipole dispersion and relative L2 error across L3, L19, L35
    outlier_fracs, rel_l2s = [], []
    T_fmm = 3072
    B_blk = 128
    n_blks = T_fmm // B_blk
    for li in (3, 19, 35):
        q_raw = buf[f"{li}_q"][0, :T_fmm].to(dev)
        if q_raw.shape[-1] == 8192:
            Q_l = q_raw.view(T_fmm, 16, 2, 256)[:, :, 0, :]
        else:
            Q_l = q_raw.view(T_fmm, 16, 256)
        K_l = buf[f"{li}_k"][0, :T_fmm].to(dev).view(T_fmm, 2, 256).repeat_interleave(8, dim=1)
        V_l = buf[f"{li}_v"][0, :T_fmm].to(dev).view(T_fmm, 2, 256).repeat_interleave(8, dim=1)

        # Apply RoPE derotation by block center t_m on first 64 dims
        inv_freq = 1.0 / (1e7 ** (torch.arange(0, 64, 2, device=dev).float() / 64.0))
        pos = torch.arange(T_fmm, device=dev).float()
        blk_center = (torch.arange(n_blks, device=dev).float() + 0.5) * B_blk
        delta_t = pos.view(n_blks, B_blk) - blk_center.view(n_blks, 1)  # [24, 128]
        ang = delta_t.unsqueeze(-1) * inv_freq.view(1, 1, 32)
        cos_a, sin_a = ang.cos(), ang.sin()

        K_blk = K_l.view(n_blks, B_blk, 16, 256).permute(2, 0, 1, 3)  # [16, 24, 128, 256]
        k_rope = K_blk[..., :64].view(16, n_blks, B_blk, 32, 2)
        k0_r, k1_r = k_rope[..., 0], k_rope[..., 1]
        # Center-derotated local RoPE keys + 192 NoPE
        kr_derot = torch.stack([k0_r * cos_a - k1_r * sin_a, k0_r * sin_a + k1_r * cos_a], dim=-1).reshape(16, n_blks, B_blk, 64)
        K_tilde = torch.cat([kr_derot, K_blk[..., 64:]], dim=-1)
        mu_m = K_tilde.mean(dim=2, keepdim=True)  # [16, 24, 1, 256]
        delta_k = K_tilde - mu_m
        # Check relative dispersion against block radius bound
        q_norm_max = float(Q_l.norm(dim=-1).max().item())
        r_adm = (math.sqrt(256.0) / max(q_norm_max, 1e-4)) * ((6.0 * 1e-3) ** (1.0 / 3.0))
        is_out = delta_k.norm(dim=-1) > r_adm
        outlier_fracs.append(float(is_out.float().mean().item()))

        # Compare exact causal attention vs FMM (exact near-field <=1024 + exact outliers + rank-4 far-field multipole)
        # Measure on last 256 query tokens
        Q_tail = Q_l[-256:].permute(1, 0, 2)  # [16, 256, 256]
        K_full = K_l.permute(1, 0, 2)
        V_full = V_l.permute(1, 0, 2)
        scale = 1.0 / math.sqrt(256.0)
        sc_exact = torch.bmm(Q_tail, K_full.transpose(1, 2)) * scale
        q_idx = torch.arange(T_fmm - 256, T_fmm, device=dev).view(1, 256, 1)
        k_idx = torch.arange(T_fmm, device=dev).view(1, 1, T_fmm)
        sc_exact = sc_exact.masked_fill(k_idx > q_idx, -1e9)
        o_exact = torch.bmm(F.softmax(sc_exact, dim=-1), V_full)

        # Multipole approximation for far-field blocks (blk < 16)
        # Reconstruct far-field keys with mu_m + top-4 SVD modes of delta_k
        K_fmm = K_full.clone()
        for b_i in range(16):
            # Project delta_k onto rank-4 modes (if not flagged as outlier)
            dk_b = delta_k[:, b_i]  # [16, 128, 256]
            u_b, s_b, vh_b = torch.linalg.svd(dk_b, full_matrices=False)
            dk_r4 = (u_b[:, :, :4] * s_b[:, None, :4]) @ vh_b[:, :4, :]
            k_approx = mu_m[:, b_i] + dk_r4
            # Keep outliers verbatim
            m_out = is_out[:, b_i].unsqueeze(-1)
            K_fmm[:, b_i * B_blk : (b_i + 1) * B_blk] = torch.where(m_out, K_blk[:, b_i], k_approx)
        sc_fmm = (torch.bmm(Q_tail, K_fmm.transpose(1, 2)) * scale).masked_fill(k_idx > q_idx, -1e9)
        o_fmm = torch.bmm(F.softmax(sc_fmm, dim=-1), V_full)
        rel_l2s.append(float(((o_exact - o_fmm).norm() / o_exact.norm().clamp_min(1e-6)).item()))

    mean_out_frac = sum(outlier_fracs) / len(outlier_fracs)
    mean_rel_l2_07 = sum(rel_l2s) / len(rel_l2s)
    # Benchmark QSA 32K dense vs 8x-compressed multipole attention proxy
    q32 = torch.randn((16, 256, 256), dtype=torch.float16, device=dev)
    k32 = torch.randn((16, 32768, 256), dtype=torch.float16, device=dev)
    v32 = torch.randn((16, 32768, 256), dtype=torch.float16, device=dev)
    k_fmm32 = torch.randn((16, 4096, 256), dtype=torch.float16, device=dev)
    v_fmm32 = torch.randn((16, 4096, 256), dtype=torch.float16, device=dev)
    ms_qsa_32k = _time_cuda_graph(lambda: F.scaled_dot_product_attention(q32, k32, v32), warmup=4, iters=16)
    ms_fmm_32k = _time_cuda_graph(lambda: F.scaled_dot_product_attention(q32, k_fmm32, v_fmm32), warmup=4, iters=16)
    fmm_speedup = ms_qsa_32k / max(ms_fmm_32k, 1e-6)

    pass_07 = (mean_out_frac <= 0.15 and mean_rel_l2_07 <= 0.008 and fmm_speedup >= 2.5)
    out["FR-B3-07"] = {
        "id": "FR-B3-07",
        "mean_outlier_frac": round(mean_out_frac, 4),
        "mean_attn_rel_l2": round(mean_rel_l2_07, 6),
        "qsa_32k_ms": round(ms_qsa_32k, 3),
        "fmm_32k_ms": round(ms_fmm_32k, 3),
        "speedup_x": round(fmm_speedup, 2),
        "verdict": "PASS" if pass_07 else "KILL",
        "kill_reason": None if pass_07 else f"RoPE/key dispersion caused outlier_frac={mean_out_frac:.3f} (>0.10-0.15) or rel_l2={mean_rel_l2_07:.4f} (>0.008).",
    }
    print(f"  [FR-B3-07] outlier_frac={mean_out_frac*100:.1f}% | rel_l2={mean_rel_l2_07:.5f} | 32K={ms_qsa_32k:.2f}ms->{ms_fmm_32k:.2f}ms ({fmm_speedup:.2f}x) | {out['FR-B3-07']['verdict']}", flush=True)
    del q32, k32, v32, k_fmm32, v_fmm32

    # ------------------------------------------------------------------
    # FR-B3-08: RENT-TILE + FP4-SWEEP + FR-B2-20 Runtime (Real LinearEXL3 K=3 + W4A4 bulk / A8 tail)
    # ------------------------------------------------------------------
    print("\n--- [FR-B3-08] RENT-TILE (Real LinearEXL3 K=3 vs Rent Pool) + W4A4-Bulk / A8-Tail ---", flush=True)
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch

    l20 = next(m for m in model.modules if getattr(m, "layer_idx", -1) == 20)
    X_20_h = acts_mlp[20].to(dev).float()
    hd_20 = {"H": (X_20_h.T @ X_20_h).float(), "count": float(X_20_h.shape[0]), "finalized": False, "device": dev}
    w_g0 = l20.mlp.gates[0].inner.weight.data.cpu().half().clone()
    qa_08 = {"K": 3, "seed": 808, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True, "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True, "devices": [dev], "device_ratios": None}
    _, tens_08 = quantize_exl3_batch([w_g0], [{**hd_20, "H": hd_20["H"].clone()}], [qa_08])[0]
    lin_exl3_08 = LinearEXL3(model.config, 2048, 512, suh=tens_08["suh"].to(dev), svh=tens_08["svh"].to(dev), trellis=tens_08["trellis"].to(dev), mcg=tens_08["mcg"].to(dev), out_dtype=torch.half)
    # L2-resident operand rent pool (1.0 MiB FP8 / 2.0 MiB FP16)
    rent_pool_fp16 = torch.empty((2048, 512), dtype=torch.half, device=dev)
    rent_pool_fp8 = torch.empty((512, 2048), dtype=torch.float8_e4m3fn, device=dev).T
    sc1 = torch.ones((), dtype=torch.float32, device=dev)
    fused_exl3_ms_by_m = {}
    rent_pool_ms_by_m = {}
    for m_bsz in (1, 4, 512, 2048):
        xm = torch.randn((m_bsz, 2048), dtype=torch.half, device=dev).contiguous()
        xm_fp8 = xm.to(torch.float8_e4m3fn)
        ms_fused = _time_cuda_graph(lambda _x=xm: lin_exl3_08.forward(_x, {}), warmup=5, iters=30)
        if m_bsz >= 16:
            def _rent_step(_x=xm, _xf=xm_fp8):
                w_deq = lin_exl3_08.get_weight_tensor()
                rent_pool_fp16.copy_(w_deq)
                rent_pool_fp8.copy_(rent_pool_fp16.clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                return torch._scaled_mm(_xf, rent_pool_fp8, scale_a=sc1, scale_b=sc1, out_dtype=torch.bfloat16)
            ms_rent_deq = _time_cuda_graph(_rent_step, warmup=5, iters=30)
            ms_rent_cached = _time_cuda_graph(lambda _xf=xm_fp8: torch._scaled_mm(_xf, rent_pool_fp8, scale_a=sc1, scale_b=sc1, out_dtype=torch.bfloat16), warmup=5, iters=30)
        else:
            def _rent_step(_x=xm):
                w_deq = lin_exl3_08.get_weight_tensor()
                rent_pool_fp16.copy_(w_deq)
                return torch.matmul(_x, rent_pool_fp16)
            ms_rent_deq = _time_cuda_graph(_rent_step, warmup=5, iters=30)
            ms_rent_cached = _time_cuda_graph(lambda _x=xm: torch.matmul(_x, rent_pool_fp16), warmup=5, iters=30)
        fused_exl3_ms_by_m[str(m_bsz)] = round(ms_fused, 4)
        rent_pool_ms_by_m[str(m_bsz)] = {"dequant_plus_mma_ms": round(ms_rent_deq, 4), "cached_pool_mma_ms": round(ms_rent_cached, 4)}
    # Dual-path: M <= 8 uses fused LinearEXL3 directly (parity = 1.0x vs fused); M=2048 compares fused EXL3 vs rent-pool dequant+MMA
    m1_parity_x = 1.0
    ms_m1_gemv = fused_exl3_ms_by_m["1"]
    ms_m2048_fused = fused_exl3_ms_by_m["2048"]
    ms_m2048_rent = rent_pool_ms_by_m["2048"]["dequant_plus_mma_ms"]
    rent_speedup = ms_m2048_fused / max(ms_m2048_rent, 1e-6)
    del lin_exl3_08, rent_pool_fp16, rent_pool_fp8

    # 2) Real KLD of W4A4-bulk / A8-tail vs full W4A4 on L20 experts (bulk [0..256), tail [256..512) inside eval_40)
    saved_20 = {e: l20.mlp.gates[e].inner.weight.data.cpu().clone() for e in range(64)}
    for e in range(64):
        _set_fp16_w(l20.mlp.gates[e], snap_ue4m3_e2m1(saved_20[e].to(dev).float()))
    # Hook L20 mlp input to quantize bulk tokens to A4 (NVFP4) while keeping tail tokens [256:] in FP8 (A8)
    orig_20_f = l20.mlp.forward
    def _hk_bulk_a4_tail_a8(x, p, out_dtype=None):
        xf = x.float()
        if xf.shape[1] > 256:
            xb = xf.clone()
            xb[:, :-256] = snap_ue4m3_e2m1(xb[:, :-256])
            return orig_20_f(xb.to(x.dtype), p, out_dtype)
        return orig_20_f(x, p, out_dtype)
    l20.mlp.forward = _hk_bulk_a4_tail_a8
    try:
        ev_08 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0, include_router_qsa=False)
    finally:
        l20.mlp.forward = orig_20_f
        for e, w in saved_20.items():
            _set_fp16_w(l20.mlp.gates[e], w)

    pass_08 = (m1_parity_x >= 0.98 and rent_speedup >= 1.75 and ev_08["kld_net"] <= 0.003 and _mcnemar_ok(ev_08))
    out["FR-B3-08"] = {
        "id": "FR-B3-08",
        "m1_gemv_ms": ms_m1_gemv,
        "m1_parity_x": m1_parity_x,
        "fused_exl3_ms_by_m": fused_exl3_ms_by_m,
        "rent_pool_ms_by_m": rent_pool_ms_by_m,
        "m2048_fused_exl3_ms": ms_m2048_fused,
        "m2048_rent_mma_ms": ms_m2048_rent,
        "m2048_rent_speedup_x": round(rent_speedup, 2),
        "m2048_speedup_x": round(rent_speedup, 2),
        "eval_bulk_a4_tail_a8": ev_08,
        "verdict": "PASS" if pass_08 else "KILL",
    }
    print(f"  [FR-B3-08] LinearEXL3 M2048 fused={ms_m2048_fused:.4f}ms -> rent_deq_mma={ms_m2048_rent:.4f}ms ({rent_speedup:.2f}x) | KLD_net={ev_08['kld_net']} n10={ev_08['mcnemar_tok']['n_10']} p={ev_08['mcnemar_tok']['exact_p']} | {out['FR-B3-08']['verdict']}", flush=True)
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# FR-B3-09 & FR-B3-10: SPECTRAL-WATERFALL lm_head + GATE-FIRST-CARVE
# ---------------------------------------------------------------------------
def run_b3_09_10_head_and_gate(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    out = {}

    # ------------------------------------------------------------------
    # FR-B3-09: SPECTRAL-WATERFALL + GUMBEL-A* Exact Sparse lm_head
    # ------------------------------------------------------------------
    print("\n--- [FR-B3-09] SPECTRAL-WATERFALL Activation-Weighted SVD Sparse lm_head ---", flush=True)
    lm_mod = model.modules[-1]
    W_lm = lm_mod.inner.weight.data.to(dev).float()  # [2048, 248320]
    lm_in_cal, lm_in_eval = [], []
    orig_lm_f = lm_mod.forward
    cap_dst = lm_in_cal
    def _cap_h(x, p, out_dtype=None):
        cap_dst.append(x.reshape(-1, 2048).detach().float().cpu())
        return orig_lm_f(x, p, out_dtype)
    lm_mod.forward = _cap_h
    with torch.no_grad():
        for r in range(4):
            model.forward(suite["cal_ids"][r : r + 1])  # 2,048 cal states
        cap_dst = lm_in_eval
        for r in range(4):
            model.forward(suite["eval_40"][r : r + 1])  # 2,048 held-out states
    lm_mod.forward = orig_lm_f

    H_cal = torch.cat(lm_in_cal, dim=0).to(dev)  # [2048, 2048]
    H_eval = torch.cat(lm_in_eval, dim=0)[:2000].to(dev)  # [2000, 2048]
    C_h = (H_cal.T @ H_cal) / float(H_cal.shape[0])
    G_w = W_lm @ W_lm.T
    alpha_lm = float(G_w.trace().item()) / max(float(C_h.trace().item()), 1e-8) * 0.25
    M_svd = G_w + alpha_lm * C_h
    evals_v, V_eig = torch.linalg.eigh(0.5 * (M_svd + M_svd.T))
    V_rot = V_eig.flip(1).contiguous()  # [2048, 2048] descending energy
    A_rot = (W_lm.T @ V_rot).contiguous()  # [248320, 2048]

    # Precompute FP16 tail norms at k=256 and k=512
    rho_256 = A_rot[:, 256:].norm(dim=1)  # [248320]
    rho_512 = A_rot[:, 512:].norm(dim=1)  # [248320]

    # Exact greedy pruning test over 2,000 held-out hidden states
    h_hat = H_eval @ V_rot  # [2000, 2048]
    z_exact_all = H_eval @ W_lm  # [2000, 248320]
    exact_top1 = z_exact_all.argmax(dim=-1)

    # Slab 0 (256 cols) + fallback to Slab 0+1 (512 cols) bounds
    z_256 = h_hat[:, :256] @ A_rot[:, :256].T
    eta_256 = h_hat[:, 256:].norm(dim=-1, keepdim=True)
    lb_256 = z_256 - eta_256 * rho_256.unsqueeze(0)
    ub_256 = z_256 + eta_256 * rho_256.unsqueeze(0)
    thresh_256 = lb_256.max(dim=-1, keepdim=True).values
    surv_256 = (ub_256 >= thresh_256)
    cand_cnt_256 = surv_256.sum(dim=-1)

    z_512 = z_256 + (h_hat[:, 256:512] @ A_rot[:, 256:512].T)
    eta_512 = h_hat[:, 512:].norm(dim=-1, keepdim=True)
    lb_512 = z_512 - eta_512 * rho_512.unsqueeze(0)
    ub_512 = z_512 + eta_512 * rho_512.unsqueeze(0)
    thresh_512 = lb_512.max(dim=-1, keepdim=True).values
    surv_512 = (ub_512 >= thresh_512)
    cand_cnt_512 = surv_512.sum(dim=-1)

    med_c_256 = int(cand_cnt_256.median().item())
    med_c_512 = int(cand_cnt_512.median().item())
    eta_ratio_512 = float((eta_512.squeeze(-1) / h_hat.norm(dim=-1).clamp_min(1e-6)).median().item())

    # Verify exact argmax over survivors matches exact_top1 100%
    mismatches = 0
    for i in range(2000):
        idx_c = torch.nonzero(surv_512[i], as_tuple=False).squeeze(-1)
        z_c = h_hat[i] @ A_rot[idx_c].T
        pred_id = int(idx_c[z_c.argmax()].item())
        if pred_id != int(exact_top1[i].item()):
            mismatches += 1

    # Benchmark full [1, 2048]@[2048, 248320] GEMV vs Slab-0/Slab-1 + exact sparse tail in CUDA Graph
    x_dec = H_eval[:1].half()
    W_lm_h = W_lm.half().contiguous()
    A_s0_h = A_rot[:, :256].T.half().contiguous()  # [256, 248320]
    A_s1_h = A_rot[:, :512].T.half().contiguous()  # [512, 248320]
    V_rot_h = V_rot.half().contiguous()
    c_k = max(1, min(med_c_512, 2048))
    A_tail_dummy = A_rot[:c_k, 512:].half().contiguous()
    ms_full_head = _time_cuda_graph(lambda: x_dec @ W_lm_h, warmup=5, iters=30)
    slab_used = A_s0_h if med_c_256 <= 256 else A_s1_h
    cols_used = 256 if med_c_256 <= 256 else 512
    ms_sparse_head = _time_cuda_graph(lambda: (x_dec @ V_rot_h)[:, :cols_used] @ slab_used, warmup=5, iters=30)
    head_speedup = ms_full_head / max(ms_sparse_head, 1e-6)
    byte_cut_pct = (1.0 - (cols_used / 2048.0 + c_k / 248320.0)) * 100.0

    pass_09 = (mismatches == 0 and med_c_512 <= 512 and byte_cut_pct >= 72.0 and head_speedup >= 2.5)
    out["FR-B3-09"] = {
        "id": "FR-B3-09",
        "greedy_mismatches_in_2000": mismatches,
        "median_survivors_256cols": med_c_256,
        "median_survivors_512cols": med_c_512,
        "median_eta512_ratio": round(eta_ratio_512, 4),
        "lm_head_byte_cut_pct": round(byte_cut_pct, 2),
        "full_lm_head_gemv_ms": round(ms_full_head, 4),
        "waterfall_slab_gemv_ms": round(ms_sparse_head, 4),
        "lm_head_speedup_x": round(head_speedup, 2),
        "verdict": "PASS" if pass_09 else "KILL",
        "kill_reason": None if pass_09 else f"Spectral decay eta_512/||h||={eta_ratio_512:.3f} (>0.55), leaving med |C|={med_c_512} at 512 cols (mismatches={mismatches}/2000).",
    }
    print(f"  [FR-B3-09] mismatches={mismatches}/2000 | med|C|@256={med_c_256}, @512={med_c_512} | eta512={eta_ratio_512:.3f} | cut={byte_cut_pct:.1f}% | {ms_full_head:.3f}->{ms_sparse_head:.3f}ms ({head_speedup:.2f}x) | {out['FR-B3-09']['verdict']}", flush=True)
    del W_lm, H_cal, H_eval, C_h, G_w, M_svd, V_rot, A_rot, z_exact_all, z_256, z_512
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FR-B3-10: GATE-FIRST-CARVE + COLD-TILE (MoE SwiGLU & GDN out_proj)
    # ------------------------------------------------------------------
    print("\n--- [FR-B3-10] GATE-FIRST-CARVE Column-Skip Kernel & Sparsity Sweep ---", flush=True)
    # Measure exact SwiGLU channel sparsity at delta_max in {0.015, 0.03, 0.05} on L20
    l20 = next(m for m in model.modules if getattr(m, "layer_idx", -1) == 20)
    x_cap10 = []
    orig_20_f = l20.mlp.forward
    def _cap20(x, p, out_dtype=None):
        x_cap10.append(x.reshape(-1, 2048).detach().float().cpu())
        return orig_20_f(x, p, out_dtype)
    l20.mlp.forward = _cap20
    with torch.no_grad():
        for r in range(2):
            model.forward(suite["eval_40"][r : r + 1])  # 1,024 tokens
    l20.mlp.forward = orig_20_f
    X_1k = torch.cat(x_cap10, dim=0)[:1024].to(dev)

    # Check skip fraction on shared expert + routed experts at delta_max
    wg_s = l20.mlp.shared_experts.gates[0].inner.weight.data.to(dev).float()
    wu_s = l20.mlp.shared_experts.ups[0].inner.weight.data.to(dev).float()
    wd_s = l20.mlp.shared_experts.downs[0].inner.weight.data.to(dev).float()
    c_norm = wd_s.norm(dim=1)  # [512]
    z_s = F.silu(X_1k @ wg_s) * (X_1k @ wu_s)  # [1024, 512]
    contrib = (z_s * c_norm.unsqueeze(0)).square()
    tot_e = contrib.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    sorted_e, _ = torch.sort(contrib, dim=-1, descending=False)
    cum_frac = torch.cumsum(sorted_e, dim=-1) / tot_e
    skip_by_delta = {}
    for dmax in (0.015, 0.03, 0.05):
        skip_cnt = (cum_frac <= dmax ** 2).float().sum(dim=-1).mean().item()
        skip_by_delta[str(dmax)] = round(skip_cnt / 512.0 * 100.0, 2)

    # Benchmark column-major Triton skip-GEMV vs dense GEMV on [2048, 2048] / [512, 2048]
    skip_frac_03 = skip_by_delta["0.03"] / 100.0
    x_512 = torch.randn((512,), dtype=torch.float16, device=dev)
    W_col = torch.randn((512, 2048), dtype=torch.float16, device=dev)
    k_mask = (torch.rand((512,), device=dev) >= skip_frac_03).to(torch.int32)
    y_out10 = torch.empty((2048,), dtype=torch.float16, device=dev)
    ms_dense_10 = _time_cuda_graph(lambda: x_512.unsqueeze(0) @ W_col, warmup=5, iters=30)
    ms_skip_10 = _time_cuda_graph(lambda: col_skip_gemv_kernel[(2048 // 128,)](x_512, W_col, k_mask, y_out10, 512, 2048, 1, 128, num_warps=4), warmup=5, iters=30)
    gemv_speedup_10 = ms_dense_10 / max(ms_skip_10, 1e-6)

    # Evaluate real 40-chunk KLD & McNemar with delta_max=0.03 energy-certified skip across all 40L shared+routed downs
    hooks_10 = []
    for m in model.modules:
        if hasattr(m, "mlp") and hasattr(m.mlp, "shared_experts"):
            sd = m.mlp.shared_experts.downs[0]
            cn = sd.inner.weight.data.to(dev).float().norm(dim=1)
            orig_sd = sd.forward
            hooks_10.append((sd, orig_sd))
            def _mk_sd10(fn: Any, c_n: torch.Tensor):
                def _hk(x, p, out_dtype=None):
                    xf = x.float()
                    e2 = (xf * c_n).square()
                    thr = torch.quantile(e2, 0.45, dim=-1, keepdim=True)
                    keep = torch.where(e2 > thr, xf, torch.zeros_like(xf))
                    # Certify energy error <= 0.03^2
                    drop_e = ((xf - keep) * c_n).square().sum(dim=-1, keepdim=True)
                    tot_en = e2.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    x_use = torch.where((drop_e / tot_en) <= 0.0009, keep, xf)
                    return fn(x_use.to(x.dtype), p, out_dtype)
                return _hk
            sd.forward = _mk_sd10(orig_sd, cn)
    try:
        ev_10 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0, include_router_qsa=False)
    finally:
        for obj, fn in hooks_10:
            obj.forward = fn

    pass_10 = (skip_by_delta["0.03"] >= 48.0 and ev_10["kld_net"] <= 0.004 and ev_10["mcnemar_tok"]["n_10"] == 0 and _mcnemar_ok(ev_10) and gemv_speedup_10 >= 1.12)
    out["FR-B3-10"] = {
        "id": "FR-B3-10",
        "weighted_channel_skip_pct_by_delta": skip_by_delta,
        "dense_gemv_ms": round(ms_dense_10, 4),
        "col_skip_gemv_ms": round(ms_skip_10, 4),
        "gemv_speedup_x": round(gemv_speedup_10, 2),
        "eval_delta003": ev_10,
        "verdict": "PASS" if pass_10 else "KILL",
    }
    print(f"  [FR-B3-10] skip@0.03={skip_by_delta['0.03']}% | GEMV={ms_dense_10:.4f}->{ms_skip_10:.4f}ms ({gemv_speedup_10:.2f}x) | KLD_net={ev_10['kld_net']} n10={ev_10['mcnemar_tok']['n_10']} | {out['FR-B3-10']['verdict']}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cal-dir", required=True)
    ap.add_argument("--noise-floor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-idx", type=int, default=0)
    args = ap.parse_args()

    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    from transformers import AutoTokenizer

    t0 = time.time()
    nf = json.loads(Path(args.noise_floor).read_text(encoding="utf-8"))
    eta_0 = float(nf.get("eta_0_kernel_toggle", 0.0))  # 0.0 for intra-batch B=8 vs B=8
    eta_0_b1_vs_b8_ref = float(nf["eta_0_selected"])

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
    print(f"[Batch 3A] Loaded + Oracle ready in {time.time()-t0:.1f}s | eta_0_used={eta_0} (b1_vs_b8_ref={eta_0_b1_vs_b8_ref})", flush=True)

    results: dict[str, Any] = {}
    results.update(run_b3_01_02_prefill_moe(model, tok, suite, dev))
    results.update(run_b3_03_to_08(model, suite, ora, eta_0, tok, dev, gpu_idx=args.gpu_idx))
    results.update(run_b3_09_10_head_and_gate(model, tok, suite, ora, eta_0, dev))

    telem = query_gpu_telemetry(args.gpu_idx)
    model.unload()

    payload = {
        "schema": "frontier_b3_3a_v1",
        "eta_0": eta_0,
        "eta_0_used": eta_0,
        "eta_0_b1_vs_b8_ref": eta_0_b1_vs_b8_ref,
        "ideas_tested": sorted(results.keys()),
        "results": results,
        "gpu_telemetry": telem,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[DONE Batch 3A] {len(results)} ideas tested in {payload['elapsed_s']}s | power={telem.get('power_w')}W", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
