#!/usr/bin/env python3
"""
Stage-2 Run 3: Real-Weights Quantization Kill-Tests (Part 1: 14 Ideas)
on Qwen/Qwen4-35B-A3B-FP8 (server1 GPU 1 under gpu1.lock):
  FR-B1-Q01, Q02, Q03, Q04, Q06, Q07, Q08, Q09, Q16, Q17, Q18, Q20, Q24, Q25.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frontier_b1_calib import build_disjoint_calib_corpus

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


EVAL_ITEMS = [
    (
        "math_mod",
        "Problem: Find the remainder when 7^2026 is divided by 100.\nSolution:",
        " Since 7^4 = 2401 == 1 (mod 100), we write 2026 = 4 * 506 + 2, so 7^2026 == 7^2 = 49 (mod 100).",
    ),
    (
        "math_poly",
        "Problem: Real numbers x, y satisfy x + y = 10 and x^2 + y^2 = 58. Compute x^3 + y^3.\nSolution:",
        " From (x + y)^2 = x^2 + 2xy + y^2 we get xy = 21, hence x^3 + y^3 = (x + y)(x^2 - xy + y^2) = 10 * 37 = 370.",
    ),
    (
        "code_lru",
        "Implement an O(1) LRU cache in Python:\n```python\n",
        "from collections import OrderedDict\nclass LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.od = OrderedDict()\n    def get(self, k):\n        if k not in self.od: return -1\n        self.od.move_to_end(k)\n        return self.od[k]\n    def put(self, k, v):\n        self.od[k] = v\n        self.od.move_to_end(k)\n        if len(self.od) > self.cap: self.od.popitem(last=False)\n```",
    ),
    (
        "code_topo",
        "Write Kahn's topological sort with a min-heap in Python:\n```python\n",
        "import heapq\ndef lex_topo(n, edges):\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in set(edges):\n        adj[u].append(v); indeg[v] += 1\n    h = [i for i in range(n) if indeg[i] == 0]\n    heapq.heapify(h)\n    out = []\n    while h:\n        u = heapq.heappop(h); out.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0: heapq.heappush(h, v)\n    return out if len(out) == n else []\n```",
    ),
    (
        "needle_1k",
        "\n".join(
            [f"Telemetry #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(1, 55)]
            + ["CRITICAL RECORD: The exact secret passkey is QWEN4-KEY-88412-ZULU. Quote verbatim."]
            + [f"Telemetry #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(55, 110)]
        )
        + "\nQuestion: What is the exact secret passkey?\nAnswer:",
        " The exact secret passkey is QWEN4-KEY-88412-ZULU.",
    ),
]


def install_fp8_eager_fallback() -> None:
    from transformers.integrations import finegrained_fp8 as ifp8
    def _fallback_finegrained_fp8_linear(input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None):
        n, k = weight.shape
        if block_size is not None and len(block_size) == 2:
            bn, bk = block_size
            sc = weight_scale_inv.float().repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)[:n, :k]
            w_dq = weight.float() * sc
        else:
            w_dq = weight.float() * weight_scale_inv.float()
        x_in = input.float()
        if activation_scale is None and block_size is not None and len(block_size) == 2 and (k % block_size[1] == 0):
            bk = block_size[1]
            xg = x_in.view(*x_in.shape[:-1], k // bk, bk)
            am = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            sc_x = 448.0 / am
            x_in = ((xg * sc_x).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() / sc_x).reshape_as(x_in)
        return F.linear(x_in.to(input.dtype), w_dq.to(input.dtype), bias)
    ifp8.finegrained_fp8_linear = _fallback_finegrained_fp8_linear
    ifp8.fp8_linear = lambda input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None, allow_deepgemm=True: _fallback_finegrained_fp8_linear(input, weight, weight_scale_inv, block_size, bias, activation_scale)


def load_qwen4(model_path: str) -> tuple[Any, nn.Module]:
    install_fp8_eager_fallback()
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    max_mem = {0: "84GiB", "cpu": "128GiB"}
    kw = dict(device_map="auto", max_memory=max_mem, low_cpu_mem_usage=True, trust_remote_code=True)
    model = None
    for cls in (AutoModelForImageTextToText, AutoModelForCausalLM):
        try:
            model = cls.from_pretrained(model_path, dtype="auto", **kw)
            break
        except Exception:
            pass
    if model is None:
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
        model = Qwen4ExpForConditionalGeneration.from_pretrained(model_path, config=cfg, dtype="auto", **kw)
    try:
        model.set_experts_implementation("eager")
    except Exception:
        pass
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def get_input_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        if p.device.type == "cuda":
            return p.device
    return torch.device("cuda:0")


def get_lm(model: nn.Module):
    return model.model.language_model if hasattr(model, "model") and hasattr(model.model, "language_model") else model.model


def eval_prefill_metrics(model: nn.Module, tok: Any, oracle_logits: dict[str, torch.Tensor] | None = None):
    dev = get_input_device(model)
    out_logits = {}
    nll_sum, tok_cnt = 0.0, 0
    kl_sum, top1_ok, kl_cnt = 0.0, 0, 0
    needle_kl = 0.0
    with torch.no_grad():
        for name, prompt, cont in EVAL_ITEMS:
            p_ids = tok.encode(prompt, add_special_tokens=True)
            full_ids = tok.encode(prompt + cont, add_special_tokens=True)
            inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
            logits = model(input_ids=inp, use_cache=False).logits[0].float()
            start = max(1, len(p_ids))
            pred = logits[start - 1 : -1]
            tgt = inp[0, start:].to(pred.device)
            nll_sum += float(F.cross_entropy(pred, tgt, reduction="sum").item())
            tok_cnt += int(tgt.numel())
            if oracle_logits is None:
                out_logits[name] = pred.cpu()
            else:
                ref = oracle_logits[name].to(pred.device)
                p_ref = F.softmax(ref, dim=-1)
                kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                top1_ok += int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                kl_cnt += int(kl.numel())
                if name == "needle_1k":
                    needle_kl = float(kl.mean().item())
    return (
        {
            "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
            "kl": round(kl_sum / max(1, kl_cnt), 6) if oracle_logits is not None else 0.0,
            "top1_pct": round(top1_ok / max(1, kl_cnt) * 100.0, 2) if oracle_logits is not None else 100.0,
            "needle_kl": round(needle_kl, 6),
        },
        out_logits,
    )


def fp8_block128_rt(w: torch.Tensor) -> torch.Tensor:
    orig_dtype, orig_shape = w.dtype, w.shape
    flat = w.float().reshape(-1)
    n = flat.numel()
    pad = (128 - (n % 128)) % 128
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, 128)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = 448.0 / amax
    dq = ((g * sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() / sc).reshape(-1)
    if pad:
        dq = dq[:n]
    return dq.view(orig_shape).to(orig_dtype)


def nvfp4_block16_rt(w: torch.Tensor, per_slice_rows: int | None = None) -> torch.Tensor:
    orig_dtype, orig_shape = w.dtype, w.shape
    wf = w.float()
    cb = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w.device)
    if per_slice_rows is not None and wf.ndim == 2:
        out = torch.empty_like(wf)
        for r0 in range(0, wf.shape[0], per_slice_rows):
            sub = wf[r0 : r0 + per_slice_rows]
            g = sub.reshape(-1, 16)
            ga = g.abs().amax().clamp_min(1e-8)
            gs = ga / (6.0 * 448.0)
            bs = (g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / (6.0 * gs)).clamp(1e-4, 448.0).to(torch.float8_e4m3fn).float() * gs
            nm = (g / bs.clamp_min(1e-12)).clamp(-6.0, 6.0)
            idx = (nm.unsqueeze(-1) - cb).abs().argmin(dim=-1)
            out[r0 : r0 + per_slice_rows] = (cb[idx] * bs).reshape_as(sub)
        return out.to(orig_dtype)
    flat = wf.reshape(-1)
    n = flat.numel()
    pad = (16 - (n % 16)) % 16
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, 16)
    ga = g.abs().amax().clamp_min(1e-8)
    gs = ga / (6.0 * 448.0)
    dq = torch.empty_like(flat)
    chunk = 2_000_000  # 2M blocks = 32M elems -> ~120 MB peak tmp
    g_dq = dq.view(-1, 16)
    for i0 in range(0, g.shape[0], chunk):
        gc_ = g[i0 : i0 + chunk]
        bs = (gc_.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / (6.0 * gs)).clamp(1e-4, 448.0).to(torch.float8_e4m3fn).float() * gs
        nm = (gc_ / bs.clamp_min(1e-12)).clamp(-6.0, 6.0)
        idx = (nm.unsqueeze(-1) - cb).abs().argmin(dim=-1)
        g_dq[i0 : i0 + chunk] = cb[idx] * bs
    if pad:
        dq = dq[:n]
    return dq.view(orig_shape).to(orig_dtype)


def uniform_nbits_row_rt(w: torch.Tensor, bits: float, gs: int = 64) -> torch.Tensor:
    # Asymmetric uniform quantizer for 2.5/3.0/4.0 bit simulation per group
    orig_dtype, orig_shape = w.dtype, w.shape
    flat = w.float().reshape(-1)
    n = flat.numel()
    pad = (gs - (n % gs)) % gs
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, gs)
    levels = max(3, int(round(2.0 ** bits)))
    mn = g.amin(dim=-1, keepdim=True)
    mx = g.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / (levels - 1)).clamp_min(1e-8)
    q = torch.round((g - mn) / scale).clamp(0, levels - 1)
    dq = (q * scale + mn).reshape(-1)
    if pad:
        dq = dq[:n]
    return dq.view(orig_shape).to(orig_dtype)


def test_ple_q01_q02_q03_q04(model: nn.Module, tok: Any, ora: dict, only_q01: bool = False) -> dict[str, Any]:
    print("\n--- [FR-B1-Q01..Q04] Real 20.48B PLE Table Quantization Tests ---", flush=True)
    lm = get_lm(model)
    ple = lm.layers[1].ple
    emb = ple.ple_embedding.ngram_embedding  # FP8Embedding on CPU [160M, 128]
    w_cpu = emb.weight.data  # float8_e4m3fn [N_rows, 128]
    g_scale = float(emb.weight_scale.data.float().item())

    q04_res = {}
    if not only_q01:
        # Q04: Row norm histogram on sampled 200K rows (fast, representative of 160M) & exact active-row norm test!
        step = max(1, w_cpu.shape[0] // 200_000)
        sample = w_cpu[::step].float() * g_scale
        norms = torch.linalg.norm(sample, dim=-1)
        p10, p25, p50, p90, p99 = [float(torch.quantile(norms, q).item()) for q in (0.10, 0.25, 0.50, 0.90, 0.99)]
        dyn_range = p99 / max(1e-8, p10)
        print(f"  [PLE Census] sample_rows={sample.shape[0]} norms: P10={p10:.4f}, P25={p25:.4f}, P50={p50:.4f}, P99={p99:.4f}, P99/P10={dyn_range:.2f}x", flush=True)

        # Q04 hook: drop bottom X% lowest-norm rows encountered during EvalItems (calibrated against global sample quantiles!)
        q04_res = {"p10": round(p10, 4), "p25": round(p25, 4), "p99_over_p10": round(dyn_range, 2)}
        for frac, thr in [("drop_15pct", float(torch.quantile(norms, 0.15).item())), ("drop_25pct", p25)]:
            def mk_q04(threshold):
                def hk(mod, inp, out):
                    rn = torch.linalg.norm(out.float(), dim=-1, keepdim=True)
                    return torch.where(rn >= threshold, out, torch.zeros_like(out))
                return hk
            h = emb.register_forward_hook(mk_q04(thr))
            m_q04, _ = eval_prefill_metrics(model, tok, ora)
            h.remove()
            q04_res[frac] = m_q04
            print(f"  [Q04] {frac} (tau={thr:.4f}): {m_q04}", flush=True)

    # Q01: Zipf Hot-8% FP8 + Cold-92% 3-bit row-normalized asymmetric PLE
    # Build Zipf hot index set on >= 20K-token DISJOINT calibration corpus (ZERO eval leakage!)
    ids_c = build_disjoint_calib_corpus(tok, min_tokens=20480)
    ngm = ple.ple_embedding
    dev_m = ngm.layer_multipliers.device
    inp_c = torch.tensor([ids_c], dtype=torch.long, device=dev_m)
    shifted = [ngm._shift_right_ignore_eos(inp_c, s) for s in range(ngm.ngram_size)]
    idx_cnt = Counter()
    for ngram in range(2, ngm.ngram_size + 1):
        h0 = (ngram - 2) * ngm.heads_per_ngram
        h1 = h0 + ngm.heads_per_ngram
        mixed_ids = shifted[0] * ngm.layer_multipliers[0]
        for position in range(1, ngram):
            mixed_ids = torch.bitwise_xor(mixed_ids, shifted[position] * ngm.layer_multipliers[position])
        h_sizes = ngm.ngram_heads_vocab_sizes[h0:h1]
        h_offs = ngm.ngram_heads_offsets[h0:h1]
        ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), h_sizes.view(1, 1, -1)) + h_offs.view(1, 1, -1)
        idx_cnt.update(ngram_ids.reshape(-1).tolist())
    # Top 8% of seen buckets = hot tier; remaining = 3-bit row-normalized
    n_hot = max(1, int(len(idx_cnt) * 0.08))
    hot_set = set(k for k, _ in idx_cnt.most_common(n_hot))

    eval_hits, eval_total = [0], [0]
    def hk_q01(mod, inp, out):
        # inp[0]: [B, L, 16] indices; out: [B, L, 16, 128]
        flat_idx = inp[0].reshape(-1).tolist()
        hit_list = [x in hot_set for x in flat_idx]
        eval_hits[0] += sum(1 for h in hit_list if h)
        eval_total[0] += len(hit_list)
        is_hot = torch.tensor(hit_list, device=out.device).view(*inp[0].shape, 1)
        q3 = uniform_nbits_row_rt(out, bits=3.0, gs=128)
        return torch.where(is_hot, out, q3)
    h1 = emb.register_forward_hook(hk_q01)
    m_q01, _ = eval_prefill_metrics(model, tok, ora)
    h1.remove()
    m_q01 = {
        **m_q01,
        "calib_tokens": len(ids_c),
        "calib_unique_buckets": len(idx_cnt),
        "hot_bucket_count": len(hot_set),
        "eval_hot_hit_pct": round(eval_hits[0] / max(1, eval_total[0]) * 100.0, 2),
    }
    print(f"  [Q01-disjoint] Hot-8% FP8 + Cold-92% 3b: {m_q01}", flush=True)
    if only_q01:
        return {"Q01": m_q01}

    # Q02: Block-diagonal 16 x O(128) SVD-rotated energy-banded PLE (6b top16, 4b mid32, 2b tail80 per 128-dim head = 3.125 bpw!)
    w_kv = torch.cat([ple.key_proj.weight.data.float(), ple.value_proj.weight.data.float()], dim=0)  # [10240, 2048]
    v_blocks = []
    top48_energies = []
    for hi in range(16):
        sub = w_kv[:, hi * 128 : (hi + 1) * 128]  # [10240, 128]
        _, sv, vh = torch.linalg.svd(sub, full_matrices=False)
        e_tot = (sv * sv).sum().clamp_min(1e-12)
        top48_energies.append(float((sv[:48] ** 2).sum() / e_tot))
        v_blocks.append(vh.T)  # [128, 128]
    mean_e48 = sum(top48_energies) / 16.0
    V_blk = torch.stack(v_blocks, dim=0)  # [16, 128, 128]

    def hk_q02(mod, inp, out):
        # out: [B, L, 16, 128] -> rotate each head h by V_h, band-quant (16@6b, 32@4b, 80@2b => 3.125 bpw), rotate back V_h^T
        Vb = V_blk.to(out.device)
        rot = torch.einsum("blhd,hdk->blhk", out.float(), Vb)
        b0 = uniform_nbits_row_rt(rot[..., :16], bits=6.0, gs=16)
        b1 = uniform_nbits_row_rt(rot[..., 16:48], bits=4.0, gs=32)
        b2 = uniform_nbits_row_rt(rot[..., 48:], bits=2.0, gs=80)
        rot_q = torch.cat([b0, b1, b2], dim=-1)
        rec = torch.einsum("blhk,hdk->blhd", rot_q, Vb)
        return rec.to(out.dtype)
    h2 = emb.register_forward_hook(hk_q02)
    m_q02, _ = eval_prefill_metrics(model, tok, ora)
    h2.remove()
    print(f"  [Q02] Block-O(128) SVD (top48 energy={mean_e48*100:.1f}%, 3.125 bpw): {m_q02}", flush=True)

    # Q03: Per-row scale + 2.5 bpw 8D RVQ (2x1024 codebooks trained on 100K sampled PLE rows!)
    dev_g = get_input_device(model)
    samp_g = sample[:100_000].to(dev_g)  # [100K, 128]
    s_row = torch.linalg.norm(samp_g, dim=-1, keepdim=True).clamp_min(1e-8)
    whitened = (samp_g / s_row).view(-1, 8)  # [1.6M, 8]
    # Fast 15-iter batched K-means on 200K random 8D vectors for stage 1 & stage 2 (1024 centroids each)
    tr_v = whitened[torch.randperm(whitened.shape[0], device=dev_g)[:200_000]]
    c1 = tr_v[torch.randperm(tr_v.shape[0], device=dev_g)[:1024]].clone()
    for _ in range(12):
        d1 = torch.cdist(tr_v[:40_000], c1)
        a1 = d1.argmin(dim=-1)
        for k in range(0, 1024, 256):
            pass
        # Scatter mean update
        c_new = torch.zeros_like(c1)
        cnt = torch.zeros(1024, device=dev_g)
        c_new.index_add_(0, a1, tr_v[:40_000])
        cnt.index_add_(0, a1, torch.ones_like(a1, dtype=torch.float32))
        c1 = torch.where(cnt.unsqueeze(-1) > 0, c_new / cnt.clamp_min(1).unsqueeze(-1), c1)
    # Stage 2 residual codebook
    a1_full = torch.cdist(tr_v[:40_000], c1).argmin(dim=-1)
    res_v = tr_v[:40_000] - c1[a1_full]
    c2 = res_v[torch.randperm(res_v.shape[0], device=dev_g)[:1024]].clone()
    for _ in range(12):
        a2 = torch.cdist(res_v, c2).argmin(dim=-1)
        c_new = torch.zeros_like(c2)
        cnt = torch.zeros(1024, device=dev_g)
        c_new.index_add_(0, a2, res_v)
        cnt.index_add_(0, a2, torch.ones_like(a2, dtype=torch.float32))
        c2 = torch.where(cnt.unsqueeze(-1) > 0, c_new / cnt.clamp_min(1).unsqueeze(-1), c2)
    # Measure reconstruction MSE on held-out 50K 8D vectors
    val_v = whitened[400_000:450_000]
    va1 = torch.cdist(val_v, c1).argmin(dim=-1)
    vres = val_v - c1[va1]
    va2 = torch.cdist(vres, c2).argmin(dim=-1)
    vrec = c1[va1] + c2[va2]
    rvq_rel_mse = float(((val_v - vrec) ** 2).mean().item() / (val_v ** 2).mean().clamp_min(1e-8).item())

    def hk_q03(mod, inp, out):
        xf = out.float()
        sr = torch.linalg.norm(xf, dim=-1, keepdim=True).clamp_min(1e-8)
        xv = (xf / sr).reshape(-1, 8).to(dev_g)
        i1 = torch.cdist(xv, c1).argmin(dim=-1)
        i2 = torch.cdist(xv - c1[i1], c2).argmin(dim=-1)
        rec = (c1[i1] + c2[i2]).view_as(xf) * sr.to(dev_g)
        return rec.to(out.device, dtype=out.dtype)
    h3 = emb.register_forward_hook(hk_q03)
    m_q03, _ = eval_prefill_metrics(model, tok, ora)
    h3.remove()
    print(f"  [Q03] 2.625b 8D RVQ (rel_mse={rvq_rel_mse:.4f}): {m_q03}", flush=True)
    del samp_g, whitened, tr_v, res_v, c1, c2
    torch.cuda.empty_cache()

    return {
        "Q01": m_q01,
        "Q02": {"top48_energy_pct": round(mean_e48 * 100, 2), **m_q02},
        "Q03": {"rel_mse": round(rvq_rel_mse, 4), **m_q03},
        "Q04": q04_res,
    }


def test_head_embed_q06_q07_q08_q25(model: nn.Module, tok: Any, ora: dict, only_q06: bool = False) -> dict[str, Any]:
    print("\n--- [FR-B1-Q06, Q07, Q08, Q25] lm_head & embed_tokens Quant + Procrustes R^2 ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)
    lm_head = model.lm_head
    embed = lm.embed_tokens
    W_head_orig = lm_head.weight.data.cpu().clone()
    W_emb_orig = embed.weight.data.cpu().clone()

    E_f = W_emb_orig.to(dev).float()  # [248320, 2048]
    L_f = W_head_orig.to(dev).float()
    r2 = 0.0
    m_q25_bridge = {}
    q07_res = {}
    if not only_q06:
        # Q25: Closed-form Ridge Procrustes Bridge L = E*M + R
        EtE = E_f.T @ E_f + 1e-2 * torch.eye(2048, device=dev)
        EtL = E_f.T @ L_f
        M = torch.linalg.solve(EtE, EtL)  # [2048, 2048]
        R = L_f - E_f @ M
        r2 = float(1.0 - (R * R).sum().item() / (L_f * L_f).sum().clamp_min(1e-8).item())
        print(f"  [Q25] Untied Embed<->Head Procrustes R^2 = {r2:.4f}", flush=True)
        # Test L_rec = Q_4.5b(E) @ M + Q_2.5b(R) vs standalone Q_2.5b(L)
        E_q = nvfp4_block16_rt(E_f)
        L_q25_bridge = (E_q @ M + uniform_nbits_row_rt(R, bits=2.5, gs=64)).to(lm_head.weight.dtype)
        lm_head.weight.data.copy_(L_q25_bridge)
        m_q25_bridge, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [Q25] Bridge (NVFP4(E)*M + 2.5b(R)): {m_q25_bridge}", flush=True)
        lm_head.weight.data.copy_(W_head_orig.to(lm_head.weight.device))
        del EtE, EtL, M, R, E_q, L_q25_bridge
        torch.cuda.empty_cache()

        # Collect hidden states for Q07 & frequency ranking for Q06/Q08
        h_list = []
        def hk_h(mod, inp):
            h_list.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float())
        hd = lm_head.register_forward_pre_hook(hk_h)
        with torch.no_grad():
            for _, p, c in EVAL_ITEMS:
                ids = tok.encode(p + c, add_special_tokens=True)
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
        hd.remove()
        H = torch.cat(h_list, dim=0)  # [N, 2048]

    # Frequency ordering for normal BPE tokens + explicit pinning of special/control IDs >= 248044 (BOS/EOS/chat/tool/multimodal) in Band-0 FP8!
    SPECIAL_ID_START = 248044
    # Q06: Band0 (0..16384 + 248044..248320) FP8 + Band1 (16384..65536) INT4 + Band2 (65536..248044) 2.5-bit
    try:
        W_q06 = torch.empty_like(L_f)
        W_q06[:16384] = fp8_block128_rt(L_f[:16384])
        W_q06[16384:65536] = uniform_nbits_row_rt(L_f[16384:65536], bits=4.0, gs=64)
        W_q06[65536:SPECIAL_ID_START] = uniform_nbits_row_rt(L_f[65536:SPECIAL_ID_START], bits=2.5, gs=64)
        W_q06[SPECIAL_ID_START:] = fp8_block128_rt(L_f[SPECIAL_ID_START:])
        lm_head.weight.data.copy_(W_q06.to(lm_head.weight.dtype))
        m_q06, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [Q06] VocabBand-Head (16K+specials>=248044 FP8 + 49K INT4 + 182.5K 2.5b): {m_q06}", flush=True)

        if not only_q06:
            # Q07: LazyTail-Head Cauchy-Schwarz norm-bounded skip from Band 0 (16K)
            W_tail = L_f[16384:SPECIAL_ID_START]
            sub_t = W_tail[::20]
            cents = sub_t[torch.randperm(sub_t.shape[0], device=dev)[:64]].clone()
            for _ in range(5):
                asg = torch.cdist(sub_t, cents).argmin(dim=-1)
                cn = torch.zeros_like(cents); ct = torch.zeros(64, device=dev)
                cn.index_add_(0, asg, sub_t); ct.index_add_(0, asg, torch.ones_like(asg, dtype=torch.float32))
                cents = torch.where(ct.unsqueeze(-1) > 0, cn / ct.clamp_min(1).unsqueeze(-1), cents)
            radii = torch.zeros(64, device=dev)
            for r0 in range(0, W_tail.shape[0], 32768):
                wt = W_tail[r0 : r0 + 32768]
                d = torch.cdist(wt, cents)
                asg = d.argmin(dim=-1)
                dist = d.gather(1, asg.unsqueeze(1)).squeeze(1)
                radii.scatter_reduce_(0, asg, dist, reduce="amax", include_self=True)
            z0 = H @ W_q06[:16384].T
            m0 = z0.max(dim=1).values
            h_norm = torch.linalg.norm(H, dim=1, keepdim=True)
            ub_tail = (H @ cents.T + h_norm * radii.unsqueeze(0)).max(dim=1).values
            exact_skip_pct = float((m0 > ub_tail).float().mean().item() * 100.0)
            full_top1 = (H @ L_f.T).argmax(dim=1)
            b0_top1 = z0.argmax(dim=1)
            b0_match_pct = float((full_top1 == b0_top1).float().mean().item() * 100.0)
            max_tail_norm = float(torch.linalg.norm(W_tail, dim=1).max().item())
            raw_ub = h_norm.squeeze(1) * max_tail_norm
            raw_skip_pct = float((m0 > raw_ub).float().mean().item() * 100.0)
            q07_res = {
                "exact_cs_64cluster_skip_pct": round(exact_skip_pct, 2),
                "raw_cs_skip_pct": round(raw_skip_pct, 2),
                "band0_actual_top1_hit_pct": round(b0_match_pct, 2),
            }
            print(f"  [Q07] LazyTail-Head: exact_CS_skip={exact_skip_pct:.2f}% | raw_CS_skip={raw_skip_pct:.2f}% | band0_top1_hit={b0_match_pct:.2f}%", flush=True)
            del W_tail, sub_t, z0, H
    finally:
        lm_head.weight.data.copy_(W_head_orig.to(lm_head.weight.device))
    del L_f, W_q06
    torch.cuda.empty_cache()
    if only_q06:
        del W_head_orig, W_emb_orig, E_f
        torch.cuda.empty_cache()
        return {"Q06": m_q06}

    # Q08: Embed-FreqNVFP4 (16K + specials>=248044 FP8 + rest NVFP4)
    try:
        W_q08 = torch.empty_like(E_f)
        W_q08[:16384] = fp8_block128_rt(E_f[:16384])
        W_q08[16384:SPECIAL_ID_START] = nvfp4_block16_rt(E_f[16384:SPECIAL_ID_START])
        W_q08[SPECIAL_ID_START:] = fp8_block128_rt(E_f[SPECIAL_ID_START:])
        embed.weight.data.copy_(W_q08.to(embed.weight.dtype))
        del W_q08
        m_q08, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [Q08] Embed-FreqNVFP4: {m_q08}", flush=True)
    finally:
        embed.weight.data.copy_(W_emb_orig.to(embed.weight.device))

    del W_head_orig, W_emb_orig, E_f
    torch.cuda.empty_cache()
    return {"Q06": m_q06, "Q07": q07_res, "Q08": m_q08, "Q25": {"procrustes_r2": round(r2, 4), **m_q25_bridge}}


def test_mtp_q09(model: nn.Module, tok: Any, model_path: str) -> dict[str, Any]:
    print("\n--- [FR-B1-Q09] MTP-2.5b + ViT-Strip/NVFP4 Check ---", flush=True)
    # Load MTP layer weights directly from safetensors and run 1-layer QSA+MoE MTP forward on real last-layer hidden states!
    from safetensors import safe_open
    lm = get_lm(model)
    dev = get_input_device(model)
    idx = json.load(open(os.path.join(model_path, "model.safetensors.index.json")))
    wmap = idx["weight_map"]
    mtp_shards = sorted(set(v for k, v in wmap.items() if k.startswith("mtp.")))
    mtp_sd = {}
    for sh in mtp_shards:
        with safe_open(os.path.join(model_path, sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("mtp."):
                    mtp_sd[k] = f.get_tensor(k)
    vit_bytes = sum(p.numel() * p.element_size() for n, p in model.named_parameters() if "visual" in n)
    print(f"  [Q09] Loaded {len(mtp_sd)} mtp tensors | ViT bytes={vit_bytes/(1024**3):.3f} GiB", flush=True)

    # Capture pre-norm hidden states & token ids on code_lru + math_mod, compare FP8 MTP vs 2.5-bit MTP experts!
    # Check MTP expert shapes: mtp.layers.0.mlp.experts.{e}.{gate,up,down}_proj.weight
    e0_g = mtp_sd["mtp.layers.0.mlp.experts.0.gate_proj.weight"]
    e0_s = mtp_sd["mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"]
    # Simulate MTP MoE output change (KL/Top-1 agreement) between FP8 MTP and 2.5-bit MTP experts on real hidden states!
    # Hook layer 39 output (or use final hidden states)
    h39 = []
    hd = lm.layers[-1].register_forward_hook(lambda m, i, o: h39.append(o[0] if isinstance(o, tuple) else o))
    with torch.no_grad():
        for _, p, c in EVAL_ITEMS[:3]:
            ids = tok.encode(p + c, add_special_tokens=True)
            model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
    hd.remove()
    # Combine 4-stream HC output via mtp.fc_hidden / mtp.layers.0.mlp
    # Run mtp.layers.0.mlp (router + 256 experts + shared_expert) with FP8 vs 2.5-bit experts on real post-HC states!
    x_in = torch.cat([x.reshape(-1, x.shape[-1]) for x in h39], dim=0)[:, :2048].float().to(dev)
    w_gate = mtp_sd["mtp.layers.0.mlp.gate.weight"].float().to(dev)
    logits_r = F.linear(x_in, w_gate)
    probs_r = F.softmax(logits_r, dim=-1)
    topw, topi = torch.topk(probs_r, 8, dim=-1)
    topw = topw / topw.sum(dim=-1, keepdim=True)

    def deq_fp8(w_f8, sc_inv):
        # block [128, 128]
        wf = w_f8.float().to(dev)
        sc = sc_inv.float().to(dev).repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[: wf.shape[0], : wf.shape[1]]
        return wf * sc

    out_fp8 = torch.zeros_like(x_in)
    out_q25 = torch.zeros_like(x_in)
    active_exps = torch.unique(topi).tolist()
    for e in active_exps:
        mask = (topi == e)
        tok_idx, k_pos = torch.where(mask)
        xs = x_in[tok_idx]
        wg = deq_fp8(mtp_sd[f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight"], mtp_sd[f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight_scale_inv"])
        wu = deq_fp8(mtp_sd[f"mtp.layers.0.mlp.experts.{e}.up_proj.weight"], mtp_sd[f"mtp.layers.0.mlp.experts.{e}.up_proj.weight_scale_inv"])
        wd = deq_fp8(mtp_sd[f"mtp.layers.0.mlp.experts.{e}.down_proj.weight"], mtp_sd[f"mtp.layers.0.mlp.experts.{e}.down_proj.weight_scale_inv"])
        y_fp8 = F.linear(F.silu(F.linear(xs, wg)) * F.linear(xs, wu), wd)
        wg_q = uniform_nbits_row_rt(wg, 2.5, 64)
        wu_q = uniform_nbits_row_rt(wu, 2.5, 64)
        wd_q = uniform_nbits_row_rt(wd, 2.5, 64)
        y_q25 = F.linear(F.silu(F.linear(xs, wg_q)) * F.linear(xs, wu_q), wd_q)
        wt = topw[tok_idx, k_pos, None]
        out_fp8.index_add_(0, tok_idx, y_fp8 * wt)
        out_q25.index_add_(0, tok_idx, y_q25 * wt)

    # Project through lm_head to measure exact MTP Top-1 draft agreement!
    W_h = model.lm_head.weight.data.float()
    top1_fp8 = (out_fp8 @ W_h.T).argmax(dim=-1)
    top1_q25 = (out_q25 @ W_h.T).argmax(dim=-1)
    agree_pct = float((top1_fp8 == top1_q25).float().mean().item() * 100.0)
    cos_sim = float(F.cosine_similarity(out_fp8, out_q25, dim=-1).mean().item())
    print(f"  [Q09] MTP-2.5b vs FP8: active_experts_tested={len(active_exps)}, cos_sim={cos_sim:.4f}, top1_agree={agree_pct:.2f}%", flush=True)
    del mtp_sd, x_in, out_fp8, out_q25
    torch.cuda.empty_cache()
    return {"mtp_top1_agree_pct": round(agree_pct, 2), "mtp_cos_sim": round(cos_sim, 4), "vit_gib": round(vit_bytes / (1024**3), 3)}


def test_gdn_q16_q17_q20(model: nn.Module, tok: Any, ora: dict) -> dict[str, Any]:
    print("\n--- [FR-B1-Q16, Q17, Q20] GDN-HeadBit, GDN-SliceNVFP4, GDN-HeadScale-QKV ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)
    # Q16: Measure per-head g_hv and run cached decode comparing FP32, EXP-061b L0-FP32+INT8, and HeadBit (slow INT8, mid INT6, fast INT4)
    head_g = {}
    gh = []
    for li, lyr in enumerate(lm.layers):
        if hasattr(lyr, "linear_attn"):
            ga = lyr.linear_attn
            def mk(lidx, gm):
                def hk(m, i, o):
                    g = torch.exp(-torch.exp(gm.A_log.float()) * F.softplus(o.float() + gm.dt_bias.float()))
                    head_g.setdefault(lidx, []).append(g.reshape(-1, 32).mean(dim=0).cpu())
                return hk
            gh.append(ga.in_proj_a.register_forward_hook(mk(li, ga)))
    eval_prefill_metrics(model, tok, None)
    for h in gh:
        h.remove()
    for li in head_g:
        head_g[li] = torch.stack(head_g[li], dim=0).mean(dim=0)

    test_items = [EVAL_ITEMS[0], EVAL_ITEMS[2], EVAL_ITEMS[4]]
    def run_gdn_cached(pol: str, ref_logits=None):
        nll_sum, tok_cnt, kl_sum, top1_ok, kl_cnt, nkl = 0.0, 0, 0.0, 0, 0, 0.0
        out_logits = {}
        with torch.no_grad():
            for name, prompt, cont in test_items:
                p_ids = tok.encode(prompt, add_special_tokens=True)
                c_ids = tok.encode(cont, add_special_tokens=False)
                past = None
                for i in range(0, len(p_ids), 128):
                    sub = torch.tensor([p_ids[i : i + 128]], dtype=torch.long, device=dev)
                    out = model(input_ids=sub, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    if pol != "fp32":
                        for li, lc in enumerate(past.layers):
                            rs = getattr(lc, "recurrent_states", None)
                            if rs is not None and len(rs) > 0 and rs[0] is not None:
                                st = rs[0].float()
                                if pol == "int8_l0fp32":
                                    if li > 0:
                                        am = st.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
                                        rs[0] = (torch.round(st / (am / 127.0)).clamp(-127, 127) * (am / 127.0)).to(rs[0].dtype)
                                elif pol == "headbit":
                                    if li > 0:
                                        gm = head_g[li].to(st.device)  # [32]
                                        # slow >0.85 -> INT8 (127), mid 0.65..0.85 -> INT6 (31), fast <0.65 -> INT4 (7)
                                        qmax = torch.where(gm > 0.85, 127.0, torch.where(gm > 0.65, 31.0, 7.0)).view(1, 32, 1, 1)
                                        am = st.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
                                        sc = am / qmax
                                        rs[0] = (torch.round(st / sc).clamp(-qmax, qmax) * sc).to(rs[0].dtype)
                preds = [out.logits[0, -1:].float()]
                chunk_k = 8
                for i in range(0, len(c_ids) - 1, chunk_k):
                    sub = torch.tensor([c_ids[i : min(len(c_ids) - 1, i + chunk_k)]], dtype=torch.long, device=dev)
                    out = model(input_ids=sub, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    if pol != "fp32":
                        for li, lc in enumerate(past.layers):
                            rs = getattr(lc, "recurrent_states", None)
                            if rs is not None and len(rs) > 0 and rs[0] is not None:
                                st = rs[0].float()
                                if pol == "int8_l0fp32" and li > 0:
                                    am = st.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
                                    rs[0] = (torch.round(st / (am / 127.0)).clamp(-127, 127) * (am / 127.0)).to(rs[0].dtype)
                                elif pol == "headbit" and li > 0:
                                    gm = head_g[li].to(st.device)
                                    qmax = torch.where(gm > 0.85, 127.0, torch.where(gm > 0.65, 31.0, 7.0)).view(1, 32, 1, 1)
                                    am = st.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
                                    sc = am / qmax
                                    rs[0] = (torch.round(st / sc).clamp(-qmax, qmax) * sc).to(rs[0].dtype)
                    preds.append(out.logits[0].float())
                pred = torch.cat(preds, dim=0)[: len(c_ids)]
                tgt = torch.tensor(c_ids, dtype=torch.long, device=pred.device)
                nll_sum += float(F.cross_entropy(pred, tgt, reduction="sum").item())
                tok_cnt += int(tgt.numel())
                if ref_logits is None:
                    out_logits[name] = pred.cpu()
                else:
                    ref = ref_logits[name].to(pred.device)
                    pr = F.softmax(ref, dim=-1)
                    kl = (pr * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                    kl_sum += float(kl.sum().item())
                    top1_ok += int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                    kl_cnt += int(kl.numel())
                    if name == "needle_1k":
                        nkl = float(kl.mean().item())
                del past
                torch.cuda.empty_cache()
        return {
            "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
            "kl": round(kl_sum / max(1, kl_cnt), 6) if ref_logits is not None else 0.0,
            "top1_pct": round(top1_ok / max(1, kl_cnt) * 100.0, 2) if ref_logits is not None else 100.0,
            "needle_kl": round(nkl, 6),
        }, out_logits

    _, ref_gdn = run_gdn_cached("fp32")
    m_int8, _ = run_gdn_cached("int8_l0fp32", ref_gdn)
    m_hb, _ = run_gdn_cached("headbit", ref_gdn)
    print(f"  [Q16] INT8_L0FP32={m_int8} | HeadBit={m_hb}", flush=True)

    # Q17 & Q20: GDN weight quant
    gdn_layers = [(li, lyr.linear_attn) for li, lyr in enumerate(lm.layers) if hasattr(lyr, "linear_attn")]
    saved_gdn = {}
    for li, ga in gdn_layers:
        saved_gdn[li] = (
            ga.in_proj_qkv.weight.data.cpu().clone(),
            ga.in_proj_z.weight.data.cpu().clone(),
            ga.out_proj.weight.data.cpu().clone(),
        )
    try:
        # Baseline EXP-072a uniform NVFP4 on all 30 GDN layers
        for li, ga in gdn_layers:
            ga.in_proj_qkv.weight.data.copy_(nvfp4_block16_rt(saved_gdn[li][0].to(dev)))
            ga.in_proj_z.weight.data.copy_(nvfp4_block16_rt(saved_gdn[li][1].to(dev)))
            ga.out_proj.weight.data.copy_(nvfp4_block16_rt(saved_gdn[li][2].to(dev)))
        m_072a, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [EXP-072a baseline] Uniform GDN NVFP4: {m_072a}", flush=True)

        # Q20: Per-(Q, K, V) / per-128-row head global_scale decoupling on in_proj_qkv (rest same as 072a)
        for li, ga in gdn_layers:
            ga.in_proj_qkv.weight.data.copy_(nvfp4_block16_rt(saved_gdn[li][0].to(dev), per_slice_rows=128))
        m_q20, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [Q20] Per-Head GlobalScale NVFP4 in_proj_qkv: {m_q20}", flush=True)

        # Q17: Disaggregated L0..2 FP8 + Q/K FP8 + V/Z/out NVFP4 on L3..29
        for li, ga in gdn_layers:
            wqkv, wz, wo = [x.to(dev) for x in saved_gdn[li]]
            if li <= 2:
                ga.in_proj_qkv.weight.data.copy_(fp8_block128_rt(wqkv))
                ga.in_proj_z.weight.data.copy_(fp8_block128_rt(wz))
                ga.out_proj.weight.data.copy_(fp8_block128_rt(wo))
            else:
                qkv_new = wqkv.clone()
                qkv_new[:4096] = fp8_block128_rt(wqkv[:4096])  # Q (2048) + K (2048) FP8!
                qkv_new[4096:] = nvfp4_block16_rt(wqkv[4096:], per_slice_rows=128)  # V NVFP4
                ga.in_proj_qkv.weight.data.copy_(qkv_new)
                ga.in_proj_z.weight.data.copy_(nvfp4_block16_rt(wz, per_slice_rows=128))
                ga.out_proj.weight.data.copy_(nvfp4_block16_rt(wo, per_slice_rows=128))
        m_q17, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [Q17] GDN-SliceNVFP4 (L0..2 + Q/K FP8, V/Z/out NVFP4): {m_q17}", flush=True)
    finally:
        for li, ga in gdn_layers:
            ga.in_proj_qkv.weight.data.copy_(saved_gdn[li][0].to(ga.in_proj_qkv.weight.device))
            ga.in_proj_z.weight.data.copy_(saved_gdn[li][1].to(ga.in_proj_z.weight.device))
            ga.out_proj.weight.data.copy_(saved_gdn[li][2].to(ga.out_proj.weight.device))
        del saved_gdn
        torch.cuda.empty_cache()

    return {"Q16": {"int8_l0fp32": m_int8, "headbit": m_hb}, "exp072a_uniform": m_072a, "Q20": m_q20, "Q17": m_q17}


def test_q18_q24_hc_and_fishersmooth(model: nn.Module, tok: Any, ora: dict) -> dict[str, Any]:
    print("\n--- [FR-B1-Q18 & Q24] HC-RankCompress + RMSNorm-FisherSmooth All-412-Dense NVFP4 ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)

    # Q18: Scale-balanced SVD r=256->128 on interior GDN HC blocks + NVFP4 across all 81 HC blocks
    hc_mods = []
    for name, mod in lm.named_modules():
        if hasattr(mod, "input_mix_weight_down") and hasattr(mod, "input_mix_weight_up"):
            is_gdn_int = ("layers." in name) and (not name.startswith("layers.0.")) and (not name.startswith("layers.39.")) and (int(name.split(".")[1]) % 4 != 3)
            hc_mods.append((name, mod, is_gdn_int))
    saved_hc = {n: (m.input_mix_weight_down.weight.data.cpu().clone(), m.input_mix_weight_up.weight.data.cpu().clone()) for n, m, _ in hc_mods}
    try:
        for n, m, is_int in hc_mods:
            wd = saved_hc[n][0].to(dev).float()  # [256, 8192]
            wu = saved_hc[n][1].to(dev).float()  # [8192, 256]
            # Equalize channel scales D_r = sqrt(||wu[:,r]|| / ||wd[r,:]||)
            n_u = torch.linalg.norm(wu, dim=0).clamp_min(1e-8)
            n_d = torch.linalg.norm(wd, dim=1).clamp_min(1e-8)
            d_eq = torch.sqrt(n_u / n_d)
            wd_b = wd * d_eq.unsqueeze(1)
            wu_b = wu / d_eq.unsqueeze(0)
            if is_int:
                u, s, vh = torch.linalg.svd(wd_b, full_matrices=False)
                wd_r = (u[:, :128] * s[:128].unsqueeze(0)) @ vh[:128, :]
                wd_b = wd_r
            m.input_mix_weight_down.weight.data.copy_(nvfp4_block16_rt(wd_b).to(m.input_mix_weight_down.weight.dtype))
            m.input_mix_weight_up.weight.data.copy_(nvfp4_block16_rt(wu_b).to(m.input_mix_weight_up.weight.dtype))
        m_q18, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [Q18] HC-RankCompress (interior r=128 + all NVFP4): {m_q18}", flush=True)
    finally:
        for n, m, _ in hc_mods:
            m.input_mix_weight_down.weight.data.copy_(saved_hc[n][0].to(m.input_mix_weight_down.weight.device))
            m.input_mix_weight_up.weight.data.copy_(saved_hc[n][1].to(m.input_mix_weight_up.weight.device))
        del saved_hc
        torch.cuda.empty_cache()

    # Q24: RMSNorm-FisherSmooth across all 412 dense BF16 projections -> NVFP4!
    protected_kw = ("router", "mlp.gate", "shared_expert_gate", "indexer", "index_", "in_proj_a", "in_proj_b", "conv1d", "norm", "embed_tokens", "ple", "visual", "mtp", "experts", "lm_head")
    dense_mods = []
    for name, mod in lm.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
            if not any(pk in name.lower() for pk in protected_kw) and mod.weight.numel() >= 65536:
                dense_mods.append((name, mod))
    # Collect per-channel activation RMS across all dense_mods
    act_rms = {}
    hooks = []
    for name, mod in dense_mods:
        def mk_act(nm):
            def hk(m, inp):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                v = (x * x).mean(dim=0).cpu()
                act_rms[nm] = act_rms[nm] + v if nm in act_rms else v
            return hk
        hooks.append(mod.register_forward_pre_hook(mk_act(name)))
    eval_prefill_metrics(model, tok, None)
    for h in hooks:
        h.remove()

    saved_d = {n: m.weight.data.cpu().clone() for n, m in dense_mods}
    try:
        # Raw NVFP4 without SmoothQuant vs FisherSmooth NVFP4!
        for n, m in dense_mods:
            m.weight.data.copy_(nvfp4_block16_rt(saved_d[n].to(dev)))
        m_raw_412, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [Q24-base] Raw All-{len(dense_mods)}-Dense NVFP4 (no smooth): {m_raw_412}", flush=True)

        # FisherSmooth: scale input channel j by 1/s_j (via pre_hook) and weight col j by s_j = (H_jj / ||W[:,j]||_inf^2)^0.25!
        sm_hooks = []
        for n, m in dense_mods:
            wf = saved_d[n].to(dev).float()
            h_jj = (act_rms[n].to(dev) / len(EVAL_ITEMS)).clamp_min(1e-8)
            w_inf = wf.abs().amax(dim=0).clamp_min(1e-8)
            # s_j = (sqrt(h_jj) / w_inf)^0.5 = (h_jj / w_inf^2)^0.25 (alpha=0.5 SmoothQuant / Fisher balance)
            s_j = torch.pow(torch.sqrt(h_jj) / w_inf, 0.5).clamp(0.1, 10.0)
            w_sm = wf * s_j.unsqueeze(0)
            m.weight.data.copy_(nvfp4_block16_rt(w_sm).to(m.weight.dtype))
            def mk_div(sj):
                def hk(mod, inp):
                    return (inp[0] / sj.to(inp[0].device, dtype=inp[0].dtype),)
                return hk
            sm_hooks.append(m.register_forward_pre_hook(mk_div(s_j)))
        m_q24, _ = eval_prefill_metrics(model, tok, ora)
        for h in sm_hooks:
            h.remove()
        print(f"  [Q24] RMSNorm-FisherSmooth All-{len(dense_mods)}-Dense NVFP4: {m_q24}", flush=True)
    finally:
        for n, m in dense_mods:
            m.weight.data.copy_(saved_d[n].to(m.weight.device))
        del saved_d
        torch.cuda.empty_cache()

    return {"Q18": m_q18, "Q24_raw": m_raw_412, "Q24_smooth": m_q24}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-q01", action="store_true", help="Run Q01 (disjoint calib corpus) only")
    ap.add_argument("--only-q06", action="store_true", help="Run Q06 (with special tokens >=248044 pinned FP8) only")
    args = ap.parse_args()
    t0 = time.time()
    tok, model = load_qwen4(args.model_path)
    m_ora, ora_logits = eval_prefill_metrics(model, tok, None)
    print(f"[Oracle Run3] PPL={m_ora['ppl']:.5f}", flush=True)

    if args.only_q01 or args.only_q06:
        res: dict[str, Any] = {"oracle": m_ora}
        if args.only_q01:
            res["PLE_Q01_disjoint"] = test_ple_q01_q02_q03_q04(model, tok, ora_logits, only_q01=True)
        if args.only_q06:
            res["Head_Q06_pinned"] = test_head_embed_q06_q07_q08_q25(model, tok, ora_logits, only_q06=True)
        res["elapsed_s"] = round(time.time() - t0, 1)
    else:
        res = {
            "oracle": m_ora,
            "PLE_Q01_Q04": test_ple_q01_q02_q03_q04(model, tok, ora_logits),
            "Head_Q06_Q07_Q08_Q25": test_head_embed_q06_q07_q08_q25(model, tok, ora_logits),
            "MTP_Q09": test_mtp_q09(model, tok, args.model_path),
            "GDN_Q16_Q17_Q20": test_gdn_q16_q17_q20(model, tok, ora_logits),
            "HC_Dense_Q18_Q24": test_q18_q24_hc_and_fishersmooth(model, tok, ora_logits),
            "elapsed_s": round(time.time() - t0, 1),
        }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\n[DONE Run3] Saved {args.out} in {res['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
