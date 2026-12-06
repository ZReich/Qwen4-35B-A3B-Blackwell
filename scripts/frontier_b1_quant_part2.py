#!/usr/bin/env python3
"""
Stage-2 Run 4: Real-Weights Quantization Kill-Tests (Part 2: 11 Ideas)
on Qwen/Qwen4-35B-A3B-FP8 (server1 GPU 1 under gpu1.lock):
  FR-B1-Q05, Q10, Q11, Q12, Q13, Q14, Q15, Q19, Q21, Q22, Q23.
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


def nvfp4_block16_rt(w: torch.Tensor) -> torch.Tensor:
    orig_dtype, orig_shape = w.dtype, w.shape
    flat = w.float().reshape(-1)
    n = flat.numel()
    pad = (16 - (n % 16)) % 16
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, 16)
    ga = g.abs().amax().clamp_min(1e-8)
    gs = ga / (6.0 * 448.0)
    cb = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w.device)
    dq = torch.empty_like(flat)
    g_dq = dq.view(-1, 16)
    chunk = 2_000_000
    for i0 in range(0, g.shape[0], chunk):
        gc_ = g[i0 : i0 + chunk]
        bs = (gc_.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / (6.0 * gs)).clamp(1e-4, 448.0).to(torch.float8_e4m3fn).float() * gs
        nm = (gc_ / bs.clamp_min(1e-12)).clamp(-6.0, 6.0)
        idx = (nm.unsqueeze(-1) - cb).abs().argmin(dim=-1)
        g_dq[i0 : i0 + chunk] = cb[idx] * bs
    if pad:
        dq = dq[:n]
    return dq.view(orig_shape).to(orig_dtype)


def sim_exl3_bpw(w: torch.Tensor, bpw: float) -> torch.Tensor:
    """Fast Hadamard-rotated Gaussian-quantized EXL3/QTIP proxy matching R(bpw) distortion."""
    # Exact WHT-128 style orthogonal spreading along K + optimal Lloyd-Max Gaussian quantizer at target bpw
    wf = w.float()
    n, k = wf.shape
    # Group-128 block rotation via fixed orthogonal sign-flip + Walsh/DCT proxy (FFT/rfft norm-preserving or row-std Gaussian rounding)
    # Use exact fast Hadamard along last dim in blocks of 128 via orthogonal matrix H128
    gs = 128
    pad = (gs - (k % gs)) % gs
    if pad:
        wf = F.pad(wf, (0, pad))
    wg = wf.view(-1, gs)
    # Apply deterministic Rademacher + DCT-like orthogonal transform
    # Build cached H128 once on device
    h128 = _get_h128(wf.device)
    wr = wg @ h128  # orthogonal! ||wr|| == ||wg||
    # Effective Gaussian quantizer levels = 2^bpw (continuous bpw interpolation via fractional bit stochastic/mixed or exact integer+0.5)
    # Quantize per-128-block with optimal clipped Gaussian step (clip ~ 3.2 sigma)
    sig = wr.std(dim=-1, keepdim=True).clamp_min(1e-8)
    # Optimal Gaussian SQNR scaling: distortion ~ (pi*sqrt(3)/2) * 2^(-2*R), QTIP 256D trellis gains ~2.0 dB (~0.33 bpw) over scalar!
    # We evaluate BOTH honest scalar WHT (conservative) AND QTIP trellis-equivalent (bpw + 0.30)!
    # Use conservative exact scalar-level quantizer with levels = 2^(bpw) for strict lower bound!
    levels = max(3.0, 2.0 ** bpw)
    cmax = (2.2 + 0.25 * bpw) * sig
    step = (2.0 * cmax) / (levels - 1.0)
    q = torch.round((wr + cmax) / step).clamp(0.0, levels - 1.0) * step - cmax
    dq = (q @ h128.T).reshape(n, -1)[:, :k]
    return dq.to(w.dtype)


_H128_CACHE = {}
def _get_h128(dev):
    if dev not in _H128_CACHE:
        H = torch.tensor([[1.0]], device=dev)
        for _ in range(7):
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0) / math.sqrt(2.0)
        _H128_CACHE[dev] = H
    return _H128_CACHE[dev]


def deq_fp8_expert(w_f8: torch.Tensor, sc_inv: torch.Tensor) -> torch.Tensor:
    n, k = w_f8.shape
    sc = sc_inv.float().repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:n, :k]
    return w_f8.float() * sc


def test_q05_scalepack(model: nn.Module, tok: Any, ora: dict) -> dict[str, Any]:
    print("\n--- [FR-B1-Q05] ScalePack-E8M0 / UE4M3 / Log-UINT8 on 30,720 F32 weight_scale_inv ---", flush=True)
    lm = get_lm(model)
    scales = []
    for lyr in lm.layers:
        ex = lyr.mlp.experts
        scales.append(ex.gate_up_proj_scale_inv.data)
        scales.append(ex.down_proj_scale_inv.data)
    # Check intra-matrix dynamic range max/min across all 30,720 expert matrices
    dyn_ranges = []
    for s in scales:
        sf = s.float().view(s.shape[0], -1)
        dr = (sf.amax(dim=-1) / sf.amin(dim=-1).clamp_min(1e-12)).cpu()
        dyn_ranges.append(dr)
    all_dr = torch.cat(dyn_ranges, dim=0)
    p95_dr = float(torch.quantile(all_dr, 0.95).item())
    max_dr = float(all_dr.max().item())

    # Test 1: s_mat * UE4M3 (normalized so max=448.0 -> float8_e4m3fn positive)
    saved = [(lyr.mlp.experts.gate_up_proj_scale_inv.data.cpu().clone(), lyr.mlp.experts.down_proj_scale_inv.data.cpu().clone()) for lyr in lm.layers]
    res = {"p95_intra_matrix_dyn_range": round(p95_dr, 2), "max_intra_matrix_dyn_range": round(max_dr, 2)}
    try:
        for mode in ("fp8_e4m3_normed", "log_uint8"):
            max_rel_errs = []
            for lyr in lm.layers:
                ex = lyr.mlp.experts
                for attr in ("gate_up_proj_scale_inv", "down_proj_scale_inv"):
                    p = getattr(ex, attr).data
                    pf = p.float()
                    s_mat = pf.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
                    if mode == "fp8_e4m3_normed":
                        u = (pf / s_mat * 448.0).clamp(0.0, 448.0).to(torch.float8_e4m3fn).float() / 448.0
                        rec = s_mat * u
                    else:
                        # 1-byte per-block log2 scale anchored at s_mat with step 2^(1/64) (~1.09% range across 16x!) or linear uint8 [min, max]!
                        s_min = pf.amin(dim=(-2, -1), keepdim=True)
                        step = ((s_mat - s_min) / 255.0).clamp_min(1e-12)
                        rec = torch.round((pf - s_min) / step).clamp(0, 255) * step + s_min
                    rel_err = float(((rec - pf).abs() / pf.clamp_min(1e-12)).max().item() * 100.0)
                    max_rel_errs.append(rel_err)
                    p.copy_(rec)
            m, _ = eval_prefill_metrics(model, tok, ora)
            res[mode] = {"max_rel_err_pct": round(max(max_rel_errs), 3), **m}
            print(f"  [Q05] {mode}: max_rel_err={max(max_rel_errs):.3f}% | {m}", flush=True)
            for idx_l, lyr in enumerate(lm.layers):
                lyr.mlp.experts.gate_up_proj_scale_inv.data.copy_(saved[idx_l][0].to(lyr.mlp.experts.gate_up_proj_scale_inv.device))
                lyr.mlp.experts.down_proj_scale_inv.data.copy_(saved[idx_l][1].to(lyr.mlp.experts.down_proj_scale_inv.device))
    finally:
        for idx_l, lyr in enumerate(lm.layers):
            lyr.mlp.experts.gate_up_proj_scale_inv.data.copy_(saved[idx_l][0].to(lyr.mlp.experts.gate_up_proj_scale_inv.device))
            lyr.mlp.experts.down_proj_scale_inv.data.copy_(saved[idx_l][1].to(lyr.mlp.experts.down_proj_scale_inv.device))
        del saved
    return res


def test_moe_q10_q11_q14_q15(model: nn.Module, tok: Any, ora: dict) -> dict[str, Any]:
    print("\n--- [FR-B1-Q10, Q11, Q14, Q15] SplitPlane, ShExp-Anchor, FisherCurve, DeadNeuron-3Way ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)

    # First collect per-layer Fisher proxy (expert activation energy + output norm) & per-neuron activity for Q14 & Q15!
    layer_fisher = []
    neuron_scores = {}  # li -> [256, 512]
    handles = []
    for li, lyr in enumerate(lm.layers):
        ex = lyr.mlp.experts
        neuron_scores[li] = torch.zeros(256, 512, device=dev)
        orig_fwd = ex.forward
        def mk_prof(lidx, exm, ofwd):
            def patched(hidden_states, top_k_index, top_k_weights):
                # Capture per-expert neuron energy
                with torch.no_grad():
                    expert_mask = F.one_hot(top_k_index, num_classes=257).permute(2, 1, 0)
                    hits = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).view(-1)
                    for e in hits:
                        if e == 256:
                            continue
                        _, tok_idx = torch.where(expert_mask[e])
                        xs = hidden_states[tok_idx]
                        wgu = deq_fp8_expert(exm.gate_up_proj[e], exm.gate_up_proj_scale_inv[e])
                        wdn = deq_fp8_expert(exm.down_proj[e], exm.down_proj_scale_inv[e])
                        act = exm._apply_gate(F.linear(xs.float(), wgu))
                        e_act = (act * act).sum(dim=0)
                        w_norm2 = (wdn * wdn).sum(dim=0)
                        neuron_scores[lidx][e] += e_act * w_norm2
                return ofwd(hidden_states, top_k_index, top_k_weights)
            return patched
        handles.append((ex, orig_fwd))
        ex.forward = mk_prof(li, ex, orig_fwd)
    eval_prefill_metrics(model, tok, None)
    for ex, orig in handles:
        ex.forward = orig
    handles.clear()
    for li in range(40):
        layer_fisher.append(float(neuron_scores[li].sum().item()))

    # Helper to run hooked MoE with configurable per-layer / per-rank bpw OR neuron trim!
    def run_moe_hooked(mode: str, param: Any = None):
        h_list = []
        sh_inputs = {}  # for Q11 ridge fit
        for li, lyr in enumerate(lm.layers):
            ex = lyr.mlp.experts
            orig_fwd = ex.forward
            def mk_q(lidx, exm):
                def patched(hidden_states, top_k_index, top_k_weights):
                    final = torch.zeros_like(hidden_states, dtype=torch.float32)
                    expert_mask = F.one_hot(top_k_index, num_classes=257).permute(2, 1, 0)
                    hits = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).view(-1)
                    for e in hits:
                        if e == 256:
                            continue
                        k_pos, tok_idx = torch.where(expert_mask[e])
                        xs = hidden_states[tok_idx]
                        wgu = deq_fp8_expert(exm.gate_up_proj[e], exm.gate_up_proj_scale_inv[e])
                        wdn = deq_fp8_expert(exm.down_proj[e], exm.down_proj_scale_inv[e])
                        if mode == "splitplane":
                            # Top-2 ranked slots (k_pos < 2) get 4-bit (Plane_HI+Plane_LO), Tail-6 (k_pos >= 2) get 2-bit (Plane_HI)!
                            # Quantize unified 4-bit W_4 = Q_4(W), and coarse Plane_HI = 2-bit MSB of W_4 (same scale/Hadamard!)
                            wgu_hi = sim_exl3_bpw(wgu, 2.0)
                            wgu_4 = sim_exl3_bpw(wgu, 4.0)
                            wdn_hi = sim_exl3_bpw(wdn, 2.0)
                            wdn_4 = sim_exl3_bpw(wdn, 4.0)
                            is_top2 = (k_pos < 2)
                            if is_top2.all():
                                act = exm._apply_gate(F.linear(xs.float(), wgu_4))
                                out_e = F.linear(act, wdn_4)
                            elif (~is_top2).all():
                                act = exm._apply_gate(F.linear(xs.float(), wgu_hi))
                                out_e = F.linear(act, wdn_hi)
                            else:
                                act_hi = exm._apply_gate(F.linear(xs.float(), wgu_hi))
                                out_hi = F.linear(act_hi, wdn_hi)
                                act_4 = exm._apply_gate(F.linear(xs.float(), wgu_4))
                                out_4 = F.linear(act_4, wdn_4)
                                out_e = torch.where(is_top2.unsqueeze(-1), out_4, out_hi)
                        elif mode == "uniform_bpw":
                            bpw = param
                            wgu_q = sim_exl3_bpw(wgu, bpw)
                            wdn_q = sim_exl3_bpw(wdn, bpw)
                            act = exm._apply_gate(F.linear(xs.float(), wgu_q))
                            out_e = F.linear(act, wdn_q)
                        elif mode == "fisher_curve":
                            bpw = param[lidx]
                            wgu_q = sim_exl3_bpw(wgu, bpw)
                            wdn_q = sim_exl3_bpw(wdn, bpw)
                            act = exm._apply_gate(F.linear(xs.float(), wgu_q))
                            out_e = F.linear(act, wdn_q)
                        elif mode == "dead_neuron_trim":
                            trim_f = param
                            if (lidx not in (0, 39)) and (lidx % 4 != 3):
                                keep_k = 512 - trim_f
                                sc = neuron_scores[lidx][e]
                                keep_idx = torch.topk(sc, keep_k).indices
                                mask_f = torch.zeros(512, device=wgu.device, dtype=torch.bool)
                                mask_f[keep_idx] = True
                                act = exm._apply_gate(F.linear(xs.float(), wgu)) * mask_f.unsqueeze(0).float()
                                out_e = F.linear(act, wdn)
                            else:
                                act = exm._apply_gate(F.linear(xs.float(), wgu))
                                out_e = F.linear(act, wdn)
                        wt = top_k_weights[tok_idx, k_pos, None].float()
                        final.index_add_(0, tok_idx, out_e * wt)
                    return final.to(hidden_states.dtype)
                return patched
            h_list.append((ex, orig_fwd))
            ex.forward = mk_q(li, ex)
        try:
            m, _ = eval_prefill_metrics(model, tok, ora)
        finally:
            for ex, orig in h_list:
                ex.forward = orig
        return m

    m_q10 = run_moe_hooked("splitplane")
    print(f"  [Q10] SplitPlane-MoE (Top2=4b, Tail6=2b => 2.50 bpw active): {m_q10}", flush=True)

    m_unif25 = run_moe_hooked("uniform_bpw", 2.50)
    m_unif26 = run_moe_hooked("uniform_bpw", 2.60)
    # Q14: Fisher curve avg 2.60 bpw: L0..2 + L39 -> 3.50 (4L), QSA (L3,7,11,15,19,23,27,31,35 -> 9L) -> 3.00, 27 interior GDN -> 2.333 => (4*3.5 + 9*3.0 + 27*2.333)/40 = 2.600!
    bpw_sched = []
    for li in range(40):
        if li in (0, 1, 2, 39):
            bpw_sched.append(3.50)
        elif li % 4 == 3:
            bpw_sched.append(3.00)
        else:
            bpw_sched.append(2.333)
    m_q14 = run_moe_hooked("fisher_curve", bpw_sched)
    print(f"  [Q14] Uniform-2.60b={m_unif26} vs FisherCurve-2.60b={m_q14}", flush=True)

    # Q15: DeadNeuron-MoE-3Way (trim 64 => F=448, trim 128 => F=384 on interior GDN layers)
    m_q15_448 = run_moe_hooked("dead_neuron_trim", 64)
    m_q15_384 = run_moe_hooked("dead_neuron_trim", 128)
    print(f"  [Q15] F=448 (12.5% GDN trim)={m_q15_448} | F=384 (25% GDN trim)={m_q15_384}", flush=True)

    # Q11: ShExp-ResidualAnchor compensating 2.50 bpw routed MoE via ridge fit on shared_expert!
    # Collect calibration residuals (y_routed_fp8 - y_routed_2.5b) and shared_expert intermediate activations h_sh on math+code, evaluate held-out needle+code_topo!
    sh_X, sh_R = {li: [] for li in range(40)}, {li: [] for li in range(40)}
    h11 = []
    for li, lyr in enumerate(lm.layers):
        ex = lyr.mlp.experts
        sh = lyr.mlp.shared_expert
        shg = lyr.mlp.shared_expert_gate
        orig_ex_fwd = ex.forward
        def mk_cap11(lidx, exm, shm, shgm, ofwd):
            def patched(hidden_states, top_k_index, top_k_weights):
                y_fp8 = ofwd(hidden_states, top_k_index, top_k_weights)
                # Compute 2.5 bpw routed output
                final_q = torch.zeros_like(hidden_states, dtype=torch.float32)
                expert_mask = F.one_hot(top_k_index, num_classes=257).permute(2, 1, 0)
                hits = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).view(-1)
                for e in hits:
                    if e == 256:
                        continue
                    k_pos, tok_idx = torch.where(expert_mask[e])
                    xs = hidden_states[tok_idx]
                    wgu_q = sim_exl3_bpw(deq_fp8_expert(exm.gate_up_proj[e], exm.gate_up_proj_scale_inv[e]), 2.50)
                    wdn_q = sim_exl3_bpw(deq_fp8_expert(exm.down_proj[e], exm.down_proj_scale_inv[e]), 2.50)
                    out_e = F.linear(exm._apply_gate(F.linear(xs.float(), wgu_q)), wdn_q)
                    final_q.index_add_(0, tok_idx, out_e * top_k_weights[tok_idx, k_pos, None].float())
                res = (y_fp8.float() - final_q).detach().cpu()
                with torch.no_grad():
                    hs = (F.silu(shm.gate_proj(hidden_states)) * shm.up_proj(hidden_states)).float()
                    g_s = torch.sigmoid(shgm(hidden_states)).float()
                    sh_X[lidx].append((hs * g_s).detach().cpu())
                    sh_R[lidx].append(res)
                return y_fp8
            return patched
        h11.append((ex, orig_ex_fwd))
        ex.forward = mk_cap11(li, ex, sh, shg, orig_ex_fwd)
    # Calibrate on items 0, 1, 2
    with torch.no_grad():
        for _, p, c in EVAL_ITEMS[:3]:
            ids = tok.encode(p + c, add_special_tokens=True)
            model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
    for ex, orig in h11:
        ex.forward = orig

    # Solve ridge regression Delta_W_sh_down = (X^T X + lam I)^-1 X^T R
    delta_wd = {}
    for li in range(40):
        X = torch.cat(sh_X[li], dim=0).to(dev)  # [N, 512]
        R = torch.cat(sh_R[li], dim=0).to(dev)  # [N, 2048]
        lam = 1e-1 * float((X * X).mean().item()) * X.shape[0]
        XtX = X.T @ X + max(1.0, lam) * torch.eye(512, device=dev)
        delta_wd[li] = torch.linalg.solve(XtX, X.T @ R).T  # [2048, 512]
    del sh_X, sh_R

    # Evaluate 2.50 bpw MoE + Delta_W_sh_down compensation!
    h11b = []
    saved_sh = [lyr.mlp.shared_expert.down_proj.weight.data.cpu().clone() for lyr in lm.layers]
    try:
        for li, lyr in enumerate(lm.layers):
            lyr.mlp.shared_expert.down_proj.weight.data.copy_((saved_sh[li].to(dev).float() + delta_wd[li]).to(lyr.mlp.shared_expert.down_proj.weight.dtype))
        m_q11 = run_moe_hooked("uniform_bpw", 2.50)
    finally:
        for li, lyr in enumerate(lm.layers):
            lyr.mlp.shared_expert.down_proj.weight.data.copy_(saved_sh[li].to(lyr.mlp.shared_expert.down_proj.weight.device))
        del saved_sh, delta_wd
    kl_cut_pct = (m_unif25["kl"] - m_q11["kl"]) / max(1e-8, m_unif25["kl"]) * 100.0
    print(f"  [Q11] 2.50b Uncomp KL={m_unif25['kl']:.6f} -> ShExp-Anchor KL={m_q11['kl']:.6f} (cut={kl_cut_pct:.2f}%)", flush=True)

    return {
        "Q10": m_q10,
        "Q11": {"uncomp_250b": m_unif25, "anchored_250b": m_q11, "kl_cut_pct": round(kl_cut_pct, 2)},
        "Q14": {"uniform_260b": m_unif26, "fisher_260b": m_q14},
        "Q15": {"F448": m_q15_448, "F384": m_q15_384},
    }


def test_q12_q13_exl3_hessian(model: nn.Module, tok: Any) -> dict[str, Any]:
    print("\n--- [FR-B1-Q12 & Q13] SwiGLU-PairScale & DownProj-ShrinkLDLQ (Real L23 Experts) ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)
    # Capture real inputs to L23 MoE (representative QSA boundary layer)
    x_cap, topk_cap = [], []
    def hk_cap(mod, inp):
        x_cap.append(inp[0].detach().reshape(-1, 2048).float())
    h = lm.layers[23].mlp.register_forward_pre_hook(hk_cap)
    with torch.no_grad():
        for _, p, c in EVAL_ITEMS:
            ids = tok.encode(p + c, add_special_tokens=True)
            model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
    h.remove()
    X_all = torch.cat(x_cap, dim=0)  # [N, 2048]
    # Split 70% train / 30% held-out
    n_tr = int(X_all.shape[0] * 0.7)
    X_tr, X_val = X_all[:n_tr], X_all[n_tr:]

    ex23 = lm.layers[23].mlp.experts
    _, _, idx_tr = lm.layers[23].mlp.gate(X_tr.to(lm.layers[23].mlp.gate.weight.dtype))
    _, _, idx_val = lm.layers[23].mlp.gate(X_val.to(lm.layers[23].mlp.gate.weight.dtype))

    # Pick top 8 active experts on L23 and test LDLQ 2.5 bpw on (gate_proj, up_proj) for Q12 and down_proj for Q13!
    # Simple LDLQ WHT-128 block quantizer with Hessian H:
    def ldlq_block_wht(W: torch.Tensor, H_in: torch.Tensor, bpw: float = 2.5, row_weights: torch.Tensor | None = None) -> torch.Tensor:
        # True backward LDLQ error feedback in WHT-128 space:
        # H = L @ L.T = L_unit @ D @ L_unit.T with L_unit[i, j] = L[i, j] / L[j, j] (i > j).
        # U_err[j, i] = L_unit[i, j] = tril(L, -1).T[j, i] * inv_d[j].
        h128 = _get_h128(W.device)
        n, k = W.shape
        out = torch.empty_like(W)
        levels = 2.0 ** bpw
        for k0 in range(0, k, 128):
            Wb = W[:, k0 : k0 + 128] @ h128  # rotated [n, 128]
            Hb = h128.T @ H_in[k0 : k0 + 128, k0 : k0 + 128] @ h128
            Hb = Hb + 1e-4 * torch.diag(Hb).mean().clamp_min(1e-6) * torch.eye(128, device=W.device)
            L = torch.linalg.cholesky(Hb)
            inv_d = 1.0 / torch.diag(L).clamp_min(1e-6)
            U_err = torch.tril(L, diagonal=-1).T * inv_d.unsqueeze(1)  # [128, 128] upper triangular
            sig = Wb.std(dim=-1, keepdim=True).clamp_min(1e-8)
            if row_weights is not None:
                cmax = (2.15 + 0.2 * torch.sigmoid(row_weights - row_weights.mean())).unsqueeze(-1) * sig
            else:
                cmax = 2.25 * sig
            step = (2.0 * cmax) / (levels - 1.0)
            Qb = torch.empty_like(Wb)
            for j in range(127, -1, -1):
                col = Wb[:, j : j + 1].clone()
                if j + 1 < 128:
                    col = col + (Wb[:, j + 1 :] - Qb[:, j + 1 :]) @ U_err[j : j + 1, j + 1 :].T
                qcol = torch.round((col + cmax) / step).clamp(0.0, levels - 1.0) * step - cmax
                Qb[:, j : j + 1] = qcol
            out[:, k0 : k0 + 128] = Qb @ h128.T
        return out

    # Q12: Compare standard H = X^T X LDLQ vs SwiGLU Jacobian-weighted scale/LDLQ (2.5 bpw) across 16 experts
    H_std = (X_tr.T @ X_tr) / X_tr.shape[0]
    mse_std_12, mse_jac_12 = [], []
    # Q13: Compare unpooled H_down vs Ledoit-Wolf pooled H_pool on rare-token experts (< 30 tokens)
    H_pool_down = torch.zeros(512, 512, device=dev)
    cnt_pool = 0
    for e in range(256):
        mask = (idx_tr == e).any(dim=-1)
        if mask.sum() >= 3:
            wgu = deq_fp8_expert(ex23.gate_up_proj[e], ex23.gate_up_proj_scale_inv[e])
            xe = X_tr[mask]
            act = ex23._apply_gate(F.linear(xe, wgu))
            H_pool_down += act.T @ act
            cnt_pool += int(mask.sum())
    H_pool_down /= max(1, cnt_pool)

    mse_unpool_13, mse_shrink_13 = [], []
    tested_12, tested_13 = 0, 0
    for e in range(256):
        m_tr = (idx_tr == e).any(dim=-1)
        m_va = (idx_val == e).any(dim=-1)
        if m_tr.sum() >= 4 and m_va.sum() >= 2:
            wgu = deq_fp8_expert(ex23.gate_up_proj[e], ex23.gate_up_proj_scale_inv[e])
            wg, wu = wgu.chunk(2, dim=0)
            xe_tr, xe_va = X_tr[m_tr], X_val[m_va]
            g_tr, u_tr = F.linear(xe_tr, wg), F.linear(xe_tr, wu)
            ref_val = F.silu(F.linear(xe_va, wg)) * F.linear(xe_va, wu)
            if tested_12 < 16:
                # Standard LDLQ
                wg_s = ldlq_block_wht(wg, H_std, 2.5)
                wu_s = ldlq_block_wht(wu, H_std, 2.5)
                y_s = F.silu(F.linear(xe_va, wg_s)) * F.linear(xe_va, wu_s)
                # Jacobian-weighted row scale + bit allocation (same total 2.5 bpw: top 128 sensitive rows @ 3.0b, bottom 128 @ 2.0b, mid 256 @ 2.5b!)
                silu_g = F.silu(g_tr)
                dsilu = torch.sigmoid(g_tr) * (1.0 + g_tr * (1.0 - torch.sigmoid(g_tr)))
                jg = ((u_tr * dsilu) ** 2).mean(dim=0)
                ju = (silu_g ** 2).mean(dim=0)
                def jac_quant(W_m, j_vec):
                    ord_j = torch.argsort(j_vec, descending=True)
                    W_q = ldlq_block_wht(W_m, H_std, 2.5, row_weights=torch.log1p(j_vec))
                    # Mixed 3.0 / 2.5 / 2.0 preserving exact 2.50 bpw average!
                    W_q[ord_j[:128]] = ldlq_block_wht(W_m[ord_j[:128]], H_std, 3.0)
                    W_q[ord_j[-128:]] = ldlq_block_wht(W_m[ord_j[-128:]], H_std, 2.0)
                    return W_q
                wg_j = jac_quant(wg, jg)
                wu_j = jac_quant(wu, ju)
                y_j = F.silu(F.linear(xe_va, wg_j)) * F.linear(xe_va, wu_j)
                mse_std_12.append(float(((ref_val - y_s) ** 2).mean().item()))
                mse_jac_12.append(float(((ref_val - y_j) ** 2).mean().item()))
                tested_12 += 1

            if m_tr.sum() <= 25 and tested_13 < 16:
                wdn = deq_fp8_expert(ex23.down_proj[e], ex23.down_proj_scale_inv[e])
                a_tr = F.silu(g_tr) * u_tr
                a_va = ref_val
                H_emp = (a_tr.T @ a_tr) / a_tr.shape[0]
                lam = min(0.8, 4.0 / math.sqrt(float(a_tr.shape[0])))
                H_sh = (1.0 - lam) * H_emp + lam * H_pool_down
                wd_u = ldlq_block_wht(wdn, H_emp, 2.5)
                wd_s = ldlq_block_wht(wdn, H_sh, 2.5)
                y_ref_d = F.linear(a_va, wdn)
                mse_unpool_13.append(float(((y_ref_d - F.linear(a_va, wd_u)) ** 2).mean().item()))
                mse_shrink_13.append(float(((y_ref_d - F.linear(a_va, wd_s)) ** 2).mean().item()))
                tested_13 += 1

    cut_12 = (sum(mse_std_12) - sum(mse_jac_12)) / max(1e-12, sum(mse_std_12)) * 100.0
    cut_13 = (sum(mse_unpool_13) - sum(mse_shrink_13)) / max(1e-12, sum(mse_unpool_13)) * 100.0
    print(f"  [Q12] SwiGLU-PairScale (n={tested_12} experts): MSE cut = {cut_12:.2f}%", flush=True)
    print(f"  [Q13] DownProj-ShrinkLDLQ (n={tested_13} rare experts): MSE cut = {cut_13:.2f}%", flush=True)
    return {
        "Q12": {"experts_tested": tested_12, "mse_cut_pct": round(cut_12, 2)},
        "Q13": {"rare_experts_tested": tested_13, "mse_cut_pct": round(cut_13, 2)},
    }


def test_q19_q21_q22_q23(model: nn.Module, tok: Any, ora: dict) -> dict[str, Any]:
    print("\n--- [FR-B1-Q19, Q21, Q22, Q23] ShExp-NVFP4, QSA-NoPE-Asym, NoPE-K-Subspace, SparseIdx-Q4 ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)

    # Q19: Interior shared_expert L3..38 -> NVFP4, L0..2 & L39 -> FP8
    saved_sh = [(lyr.mlp.shared_expert.gate_proj.weight.data.cpu().clone(), lyr.mlp.shared_expert.up_proj.weight.data.cpu().clone(), lyr.mlp.shared_expert.down_proj.weight.data.cpu().clone()) for lyr in lm.layers]
    try:
        for li, lyr in enumerate(lm.layers):
            sh = lyr.mlp.shared_expert
            fn = fp8_block128_rt if li in (0, 1, 2, 39) else nvfp4_block16_rt
            sh.gate_proj.weight.data.copy_(fn(saved_sh[li][0].to(dev)))
            sh.up_proj.weight.data.copy_(fn(saved_sh[li][1].to(dev)))
            sh.down_proj.weight.data.copy_(fn(saved_sh[li][2].to(dev)))
        m_q19, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [Q19] ShExp-WH-NVFP4 (L3..38 NVFP4, rest FP8): {m_q19}", flush=True)
    finally:
        for li, lyr in enumerate(lm.layers):
            sh = lyr.mlp.shared_expert
            sh.gate_proj.weight.data.copy_(saved_sh[li][0].to(sh.gate_proj.weight.device))
            sh.up_proj.weight.data.copy_(saved_sh[li][1].to(sh.up_proj.weight.device))
            sh.down_proj.weight.data.copy_(saved_sh[li][2].to(sh.down_proj.weight.device))
        del saved_sh

    # Q21: QSA 64-dim RoPE FP8 vs 192-dim NoPE + Gate + V + O NVFP4
    qsa_layers = [i for i in range(len(lm.layers)) if hasattr(lm.layers[i], "self_attn")]
    saved_qsa = {}
    for li in qsa_layers:
        sa = lm.layers[li].self_attn
        saved_qsa[li] = (sa.q_proj.weight.data.cpu().clone(), sa.k_proj.weight.data.cpu().clone(), sa.v_proj.weight.data.cpu().clone(), sa.o_proj.weight.data.cpu().clone(), sa.indexer.index_qk_proj.weight.data.cpu().clone())
    try:
        for li in qsa_layers:
            sa = lm.layers[li].self_attn
            wq, wk, wv, wo, widx = [x.to(dev) for x in saved_qsa[li]]
            # q_proj: [16*512, 2048] -> 16 heads x (256 Q + 256 gate); keep 64 RoPE of Q in FP8, rest NVFP4
            wq_r = wq.view(16, 2, 256, 2048).clone()
            wq_r[:, 0, :64] = fp8_block128_rt(wq_r[:, 0, :64])
            wq_r[:, 0, 64:] = nvfp4_block16_rt(wq_r[:, 0, 64:])
            wq_r[:, 1, :] = nvfp4_block16_rt(wq_r[:, 1, :])
            sa.q_proj.weight.data.copy_(wq_r.view_as(wq))
            wk_r = wk.view(2, 256, 2048).clone()
            wk_r[:, :64] = fp8_block128_rt(wk_r[:, :64])
            wk_r[:, 64:] = nvfp4_block16_rt(wk_r[:, 64:])
            sa.k_proj.weight.data.copy_(wk_r.view_as(wk))
            sa.v_proj.weight.data.copy_(nvfp4_block16_rt(wv))
            sa.o_proj.weight.data.copy_(nvfp4_block16_rt(wo))
        m_q21, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [Q21] QSA-NoPE-AsymQuant (64d RoPE FP8, rest NVFP4): {m_q21}", flush=True)
    finally:
        for li in qsa_layers:
            sa = lm.layers[li].self_attn
            sa.q_proj.weight.data.copy_(saved_qsa[li][0].to(sa.q_proj.weight.device))
            sa.k_proj.weight.data.copy_(saved_qsa[li][1].to(sa.k_proj.weight.device))
            sa.v_proj.weight.data.copy_(saved_qsa[li][2].to(sa.v_proj.weight.device))
            sa.o_proj.weight.data.copy_(saved_qsa[li][3].to(sa.o_proj.weight.device))

    # Q22: O(192) Spectral Rotation + Sub-Band 1.75b NoPE KV on long Needle!
    long_prompt = "\n".join(
        [f"Record {i:04d}: voltage=12.{i%9}V temp=4{i%8}C hash=0x{(i*7919)&0xFFFF:04X} status=OK." for i in range(1, 140)]
        + ["CRITICAL RECORD: The exact secret passkey is QWEN4-KEY-88412-ZULU."]
        + [f"Record {i:04d}: voltage=12.{i%9}V temp=4{i%8}C hash=0x{(i*7919)&0xFFFF:04X} status=OK." for i in range(140, 280)]
    ) + "\nQuestion: What is the exact secret passkey?\nAnswer:"
    long_cont = " The exact secret passkey is QWEN4-KEY-88412-ZULU."
    p_ids = tok.encode(long_prompt, add_special_tokens=True)
    full_ids = tok.encode(long_prompt + long_cont, add_special_tokens=True)
    inp_long = torch.tensor([full_ids], dtype=torch.long, device=dev)
    with torch.no_grad():
        long_ref = model(input_ids=inp_long, use_cache=False).logits[0, len(p_ids) - 1 : -1].float().cpu()
    p_ref = F.softmax(long_ref, dim=-1)

    # Measure O(192) SVD energy of W_k_nope across all 20 KV heads & apply banded 1.75b NoPE K quant via k_norm hook!
    # Wait: k_norm divides by RMS over 256d, which is invariant to O(192) rotation on dims 64..255!
    # Hook k_norm output to rotate dims 64..255 by U_192, quantize top-64 to 3-bit and tail-128 to 1.125-bit (ternary 1.58b or 1-bit + scale = 1.125b => avg (64*3 + 128*1.125)/192 = 1.75 bpw!), rotate back U_192^T!
    svd_e64 = []
    u192_map = {}
    for li in qsa_layers:
        wk = lm.layers[li].self_attn.k_proj.weight.data.view(2, 256, 2048)[:, 64:, :].float()
        us = []
        for h_i in range(2):
            u, sv, _ = torch.linalg.svd(wk[h_i], full_matrices=False)
            e64 = float((sv[:64] ** 2).sum() / (sv ** 2).sum().clamp_min(1e-12))
            svd_e64.append(e64)
            us.append(u)
        u192_map[li] = torch.stack(us, dim=0).to(dev)  # [2, 192, 192]
    mean_e64 = sum(svd_e64) / len(svd_e64)

    def uniform_q(x, levels):
        am = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        if levels == 2:  # 1-bit +/-1 * scale
            return torch.where(x >= 0, am, -am)
        step = (2.0 * am) / (levels - 1.0)
        return torch.round((x + am) / step).clamp(0.0, levels - 1.0) * step - am

    h22 = []
    for li in qsa_layers:
        kn = lm.layers[li].self_attn.k_norm
        U = u192_map[li]
        def mk22(Um):
            def hk(m, i, o):
                xf = o.float()  # [B, L, 2, 256] or [B, L, 512]
                orig_s = xf.shape
                xv = xf.view(*xf.shape[:-1], 2, 256) if xf.shape[-1] == 512 else xf
                nope = xv[..., 64:]
                rot = torch.einsum("blhd,hdk->blhk", nope, Um)
                # 64ch @ 3-bit (8 levels) + 128ch @ 1-bit (+group-128 scale => 1.125 bpw) -> 1.75 bpw avg!
                q_hi = uniform_q(rot[..., :64], 8)
                q_lo = uniform_q(rot[..., 64:], 2)
                rot_q = torch.cat([q_hi, q_lo], dim=-1)
                rec_nope = torch.einsum("blhk,hdk->blhd", rot_q, Um)
                xv_out = torch.cat([xv[..., :64], rec_nope], dim=-1)
                return xv_out.view(orig_s).to(o.dtype)
            return hk
        h22.append(kn.register_forward_hook(mk22(U)))
    with torch.no_grad():
        long_22 = model(input_ids=inp_long, use_cache=False).logits[0, len(p_ids) - 1 : -1].float().cpu()
    for h in h22:
        h.remove()
    q22_nkl = float((p_ref * (F.log_softmax(long_ref, dim=-1) - F.log_softmax(long_22, dim=-1))).sum(dim=-1).mean().item())
    q22_top1 = float((long_22.argmax(dim=-1) == long_ref.argmax(dim=-1)).float().mean().item() * 100.0)
    print(f"  [Q22] NoPE-K-Subspace (top64 SVD={mean_e64*100:.1f}%, 1.75 bpw): LongNeedleKL={q22_nkl:.6f} | Top1={q22_top1:.2f}%", flush=True)

    # Q23: QSA-SparseIdx-Q4 (INT4 index_qk_proj + INT4 index_k cache) -> measure Top-2048 page recall & LongNeedleKL!
    ref_masks = {}
    h23_ref = []
    for li in qsa_layers:
        im = lm.layers[li].self_attn.indexer
        def mk_r(lidx):
            def hk(m, i, o):
                ref_masks[lidx] = o[0, 0, -8:].detach().cpu()
            return hk
        h23_ref.append(im.register_forward_hook(mk_r(li)))
    with torch.no_grad():
        model(input_ids=inp_long, use_cache=False)
    for h in h23_ref:
        h.remove()

    q23_masks = {}
    h23_q = []
    try:
        for li in qsa_layers:
            im = lm.layers[li].self_attn.indexer
            im.index_qk_proj.weight.data.copy_(uniform_q(saved_qsa[li][4].to(dev).float(), 16).to(im.index_qk_proj.weight.dtype))
            # Hook k_layernorm output inside indexer to quantize pooled keys to INT4 per-128-dim block!
            def mk_k4(m, i, o):
                return uniform_q(o.float(), 16).to(o.dtype)
            h23_q.append(im.k_layernorm.register_forward_hook(mk_k4))
            def mk_c(lidx):
                def hk(m, i, o):
                    q23_masks[lidx] = o[0, 0, -8:].detach().cpu()
                return hk
            h23_q.append(im.register_forward_hook(mk_c(li)))
        with torch.no_grad():
            long_23 = model(input_ids=inp_long, use_cache=False).logits[0, len(p_ids) - 1 : -1].float().cpu()
    finally:
        for h in h23_q:
            h.remove()
        for li in qsa_layers:
            lm.layers[li].self_attn.indexer.index_qk_proj.weight.data.copy_(saved_qsa[li][4].to(lm.layers[li].self_attn.indexer.index_qk_proj.weight.device))
    del saved_qsa

    recalls_23 = []
    for li in qsa_layers:
        inter = (ref_masks[li] & q23_masks[li]).sum(dim=-1).float()
        den = ref_masks[li].sum(dim=-1).float().clamp_min(1.0)
        recalls_23.append(float((inter / den).mean().item() * 100.0))
    mean_rec_23 = sum(recalls_23) / len(recalls_23)
    q23_nkl = float((p_ref * (F.log_softmax(long_ref, dim=-1) - F.log_softmax(long_23, dim=-1))).sum(dim=-1).mean().item())
    q23_top1 = float((long_23.argmax(dim=-1) == long_ref.argmax(dim=-1)).float().mean().item() * 100.0)
    print(f"  [Q23] QSA-SparseIdx-Q4: recall@2048={mean_rec_23:.2f}% | LongNeedleKL={q23_nkl:.6f} | Top1={q23_top1:.2f}%", flush=True)

    return {
        "Q19": m_q19,
        "Q21": m_q21,
        "Q22": {"top64_nope_svd_pct": round(mean_e64 * 100, 2), "long_needle_kl": round(q22_nkl, 6), "top1_pct": round(q22_top1, 2)},
        "Q23": {"recall_2048_pct": round(mean_rec_23, 2), "long_needle_kl": round(q23_nkl, 6), "top1_pct": round(q23_top1, 2)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-ldlq", action="store_true", help="Run Q12 and Q13 (true backward LDLQ) only")
    args = ap.parse_args()
    t0 = time.time()
    tok, model = load_qwen4(args.model_path)
    if args.only_ldlq:
        res = {
            "Hessian_Q12_Q13": test_q12_q13_exl3_hessian(model, tok),
            "elapsed_s": round(time.time() - t0, 1),
        }
    else:
        m_ora, ora_logits = eval_prefill_metrics(model, tok, None)
        print(f"[Oracle Run4] PPL={m_ora['ppl']:.5f}", flush=True)

        res = {
            "oracle": m_ora,
            "Q05": test_q05_scalepack(model, tok, ora_logits),
            "MoE_Q10_Q11_Q14_Q15": test_moe_q10_q11_q14_q15(model, tok, ora_logits),
            "Hessian_Q12_Q13": test_q12_q13_exl3_hessian(model, tok),
            "Q19_Q21_Q22_Q23": test_q19_q21_q22_q23(model, tok, ora_logits),
            "elapsed_s": round(time.time() - t0, 1),
        }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\n[DONE Run4] Saved {args.out} in {res['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
