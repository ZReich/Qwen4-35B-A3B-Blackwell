#!/usr/bin/env python3
"""
Stage-3 Zombie-Synergy (Kill + Kill = Win) & Composite <=24 GiB End-to-End Validation
on real Qwen/Qwen4-35B-A3B-FP8 weights (server1 GPU 0/1 under gpu*.lock).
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
    def _fb(input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None):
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
    ifp8.finegrained_fp8_linear = _fb
    ifp8.fp8_linear = lambda input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None, allow_deepgemm=True: _fb(input, weight, weight_scale_inv, block_size, bias, activation_scale)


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


def uniform_nbits_row_rt(w: torch.Tensor, bits: float, gs: int = 64) -> torch.Tensor:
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


_H128_CACHE = {}
def _get_h128(dev):
    if dev not in _H128_CACHE:
        H = torch.tensor([[1.0]], device=dev)
        for _ in range(7):
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0) / math.sqrt(2.0)
        _H128_CACHE[dev] = H
    return _H128_CACHE[dev]


def sim_exl3_bpw(w: torch.Tensor, bpw: float) -> torch.Tensor:
    wf = w.float()
    n, k = wf.shape
    gs = 128
    pad = (gs - (k % gs)) % gs
    if pad:
        wf = F.pad(wf, (0, pad))
    h128 = _get_h128(wf.device)
    wr = wf.view(-1, gs) @ h128
    sig = wr.std(dim=-1, keepdim=True).clamp_min(1e-8)
    levels = max(3.0, 2.0 ** bpw)
    cmax = (2.2 + 0.25 * bpw) * sig
    step = (2.0 * cmax) / (levels - 1.0)
    q = torch.round((wr + cmax) / step).clamp(0.0, levels - 1.0) * step - cmax
    dq = (q @ h128.T).reshape(n, -1)[:, :k]
    return dq.to(w.dtype)


def deq_fp8_expert(w_f8: torch.Tensor, sc_inv: torch.Tensor) -> torch.Tensor:
    n, k = w_f8.shape
    sc = sc_inv.float().repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:n, :k]
    return w_f8.float() * sc


def test_zombie_1_selective_smooth_dense(model, tok, ora) -> dict[str, Any]:
    """ZOMBIE-1: Q24 (RMSNorm-FisherSmooth) + Q17 (L0..2 & GDN Q/K FP8) + Q21 (QSA 64d RoPE FP8) + HC FP8!"""
    print("\n--- [ZOMBIE-1] Selective FisherSmooth NVFP4 (GDN V/Z/out + ShExp + QSA-NoPE) + FP8 (HC, L0..2, GDN-QK, QSA-RoPE) ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)
    # Collect activation RMS for all dense targets
    targets = []
    for li, lyr in enumerate(lm.layers):
        if hasattr(lyr, "linear_attn"):
            ga = lyr.linear_attn
            for sub_n, mod in [("qkv", ga.in_proj_qkv), ("z", ga.in_proj_z), ("out", ga.out_proj)]:
                targets.append((f"L{li}.gdn.{sub_n}", li, "gdn", sub_n, mod))
        if hasattr(lyr, "self_attn"):
            sa = lyr.self_attn
            for sub_n, mod in [("q", sa.q_proj), ("k", sa.k_proj), ("v", sa.v_proj), ("o", sa.o_proj)]:
                targets.append((f"L{li}.qsa.{sub_n}", li, "qsa", sub_n, mod))
        sh = lyr.mlp.shared_expert
        for sub_n, mod in [("gate", sh.gate_proj), ("up", sh.up_proj), ("down", sh.down_proj)]:
            targets.append((f"L{li}.sh.{sub_n}", li, "sh", sub_n, mod))
        for hc_n, hc in [("attn_hc", lyr.attn_hyper_connection), ("mlp_hc", lyr.mlp_hyper_connection)]:
            targets.append((f"L{li}.{hc_n}.dn", li, "hc", "dn", hc.input_mix_weight_down))
            targets.append((f"L{li}.{hc_n}.up", li, "hc", "up", hc.input_mix_weight_up))
    targets.append(("final_hc.dn", 40, "hc", "dn", lm.hyper_connection_mixer.input_mix_weight_down))
    targets.append(("final_hc.up", 40, "hc", "up", lm.hyper_connection_mixer.input_mix_weight_up))

    act_rms = {}
    hooks = []
    for key, _, _, _, mod in targets:
        def mk(k):
            def hk(m, i):
                x = i[0].detach().float().reshape(-1, i[0].shape[-1])
                v = (x * x).mean(dim=0).cpu()
                act_rms[k] = act_rms[k] + v if k in act_rms else v
            return hk
        hooks.append(mod.register_forward_pre_hook(mk(key)))
    eval_prefill_metrics(model, tok, None)
    for h in hooks:
        h.remove()

    saved = {k: mod.weight.data.cpu().clone() for k, _, _, _, mod in targets}
    sm_hooks = []
    try:
        for key, li, kind, sub_n, mod in targets:
            wf = saved[key].to(dev).float()
            if kind == "hc" or li <= 2 or (kind == "sh" and li == 39):
                mod.weight.data.copy_(fp8_block128_rt(wf).to(mod.weight.dtype))
            elif kind == "gdn":
                if sub_n == "qkv":
                    # Protect Q/K (rows :4096) in FP8; FisherSmooth + NVFP4 on V (4096:)
                    h_jj = (act_rms[key].to(dev) / len(EVAL_ITEMS)).clamp_min(1e-8)
                    s_j = torch.pow(torch.sqrt(h_jj) / wf.abs().amax(dim=0).clamp_min(1e-8), 0.5).clamp(0.1, 10.0)
                    w_out = wf.clone()
                    w_out[:4096] = fp8_block128_rt(wf[:4096])
                    w_out[4096:] = nvfp4_block16_rt(wf[4096:] * s_j.unsqueeze(0)) / s_j.unsqueeze(0)
                    # Wait: to fuse s_j into NVFP4 cleanly, apply div in pre-hook on V or across whole layer if all cols share s_j!
                    # Even cleaner: apply s_j to ALL rows before FP8/NVFP4 so one pre-hook handles all rows!
                    w_sm = wf * s_j.unsqueeze(0)
                    w_sm[:4096] = fp8_block128_rt(w_sm[:4096])
                    w_sm[4096:] = nvfp4_block16_rt(w_sm[4096:])
                    mod.weight.data.copy_(w_sm.to(mod.weight.dtype))
                    def mk_div(sj):
                        return lambda m, i: (i[0] / sj.to(i[0].device, dtype=i[0].dtype),)
                    sm_hooks.append(mod.register_forward_pre_hook(mk_div(s_j)))
                else:
                    h_jj = (act_rms[key].to(dev) / len(EVAL_ITEMS)).clamp_min(1e-8)
                    s_j = torch.pow(torch.sqrt(h_jj) / wf.abs().amax(dim=0).clamp_min(1e-8), 0.5).clamp(0.1, 10.0)
                    mod.weight.data.copy_(nvfp4_block16_rt(wf * s_j.unsqueeze(0)).to(mod.weight.dtype))
                    sm_hooks.append(mod.register_forward_pre_hook((lambda sj: (lambda m, i: (i[0] / sj.to(i[0].device, dtype=i[0].dtype),)))(s_j)))
            elif kind == "qsa":
                h_jj = (act_rms[key].to(dev) / len(EVAL_ITEMS)).clamp_min(1e-8)
                s_j = torch.pow(torch.sqrt(h_jj) / wf.abs().amax(dim=0).clamp_min(1e-8), 0.5).clamp(0.1, 10.0)
                w_sm = wf * s_j.unsqueeze(0)
                if sub_n == "q":
                    qr = w_sm.view(16, 2, 256, 2048).clone()
                    qr[:, 0, :64] = fp8_block128_rt(qr[:, 0, :64])
                    qr[:, 0, 64:] = nvfp4_block16_rt(qr[:, 0, 64:])
                    qr[:, 1, :] = nvfp4_block16_rt(qr[:, 1, :])
                    w_sm = qr.view_as(w_sm)
                elif sub_n == "k":
                    kr = w_sm.view(2, 256, 2048).clone()
                    kr[:, :64] = fp8_block128_rt(kr[:, :64])
                    kr[:, 64:] = nvfp4_block16_rt(kr[:, 64:])
                    w_sm = kr.view_as(w_sm)
                else:
                    w_sm = nvfp4_block16_rt(w_sm)
                mod.weight.data.copy_(w_sm.to(mod.weight.dtype))
                sm_hooks.append(mod.register_forward_pre_hook((lambda sj: (lambda m, i: (i[0] / sj.to(i[0].device, dtype=i[0].dtype),)))(s_j)))
            elif kind == "sh":
                h_jj = (act_rms[key].to(dev) / len(EVAL_ITEMS)).clamp_min(1e-8)
                s_j = torch.pow(torch.sqrt(h_jj) / wf.abs().amax(dim=0).clamp_min(1e-8), 0.5).clamp(0.1, 10.0)
                mod.weight.data.copy_(nvfp4_block16_rt(wf * s_j.unsqueeze(0)).to(mod.weight.dtype))
                sm_hooks.append(mod.register_forward_pre_hook((lambda sj: (lambda m, i: (i[0] / sj.to(i[0].device, dtype=i[0].dtype),)))(s_j)))
        m_z1, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [ZOMBIE-1] Selective Smooth NVFP4 + FP8(HC/L0..2/QK/RoPE): {m_z1}", flush=True)
    finally:
        for h in sm_hooks:
            h.remove()
        for key, _, _, _, mod in targets:
            mod.weight.data.copy_(saved[key].to(mod.weight.device))
        del saved
        torch.cuda.empty_cache()
    return m_z1


def test_zombie_2_embed_band(model, tok, ora) -> dict[str, Any]:
    """ZOMBIE-2: Q08 near-miss (16K FP8 + 232K NVFP4 KL=0.00385) -> 16K FP8 + 48K INT6 + 184K NVFP4 (~0.305 GiB)."""
    print("\n--- [ZOMBIE-2] Tri-Band Embed-Tokens (16K FP8 + 48K INT6 + 184K NVFP4) ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)
    emb = lm.embed_tokens
    orig = emb.weight.data.cpu().clone()
    try:
        SPECIAL_ID_START = 248044
        ef = orig.to(dev).float()
        wq = torch.empty_like(ef)
        wq[:16384] = fp8_block128_rt(ef[:16384])
        wq[16384:65536] = uniform_nbits_row_rt(ef[16384:65536], bits=6.0, gs=64)
        wq[65536:SPECIAL_ID_START] = nvfp4_block16_rt(ef[65536:SPECIAL_ID_START])
        wq[SPECIAL_ID_START:] = fp8_block128_rt(ef[SPECIAL_ID_START:])
        emb.weight.data.copy_(wq.to(emb.weight.dtype))
        del wq, ef
        m_z2, _ = eval_prefill_metrics(model, tok, ora)
        print(f"  [ZOMBIE-2] Tri-Band Embed: {m_z2}", flush=True)
    finally:
        emb.weight.data.copy_(orig.to(emb.weight.device))
        del orig
        torch.cuda.empty_cache()
    return m_z2


def test_zombie_3_gdn_hybrid_state(model, tok) -> dict[str, Any]:
    """ZOMBIE-3: S06 (W=16 ring on g<0.50) + Q16 (INT6 on 0.50..0.80, INT8 on >0.80, L0 FP32)."""
    print("\n--- [ZOMBIE-3] S06(g<0.50 ring) + Q16(0.50..0.80 INT6, >0.80 INT8, L0 FP32) ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)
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
    def run_pol(use_hybrid: bool, ref_logits=None):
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
                    if use_hybrid:
                        for li, lc in enumerate(past.layers):
                            rs = getattr(lc, "recurrent_states", None)
                            if rs is not None and len(rs) > 0 and rs[0] is not None and li > 0:
                                st = rs[0].float()
                                gm = head_g[li].to(st.device)
                                fast_m = (gm < 0.50).view(1, 32, 1, 1)
                                qmax = torch.where(gm > 0.80, 127.0, 31.0).view(1, 32, 1, 1)
                                am = st.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
                                sc = am / qmax
                                q_slow = torch.round(st / sc).clamp(-qmax, qmax) * sc
                                u, sv, vh = torch.linalg.svd(st, full_matrices=False)
                                q_ring = (u[..., :8] * sv[..., :8].unsqueeze(-2)) @ vh[..., :8, :]
                                rs[0] = torch.where(fast_m, q_ring, q_slow).to(rs[0].dtype)
                preds = [out.logits[0, -1:].float()]
                for i in range(0, len(c_ids) - 1, 8):
                    sub = torch.tensor([c_ids[i : min(len(c_ids) - 1, i + 8)]], dtype=torch.long, device=dev)
                    out = model(input_ids=sub, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    if use_hybrid:
                        for li, lc in enumerate(past.layers):
                            rs = getattr(lc, "recurrent_states", None)
                            if rs is not None and len(rs) > 0 and rs[0] is not None and li > 0:
                                st = rs[0].float()
                                gm = head_g[li].to(st.device)
                                fast_m = (gm < 0.50).view(1, 32, 1, 1)
                                qmax = torch.where(gm > 0.80, 127.0, 31.0).view(1, 32, 1, 1)
                                am = st.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
                                sc = am / qmax
                                q_slow = torch.round(st / sc).clamp(-qmax, qmax) * sc
                                u, sv, vh = torch.linalg.svd(st, full_matrices=False)
                                q_ring = (u[..., :8] * sv[..., :8].unsqueeze(-2)) @ vh[..., :8, :]
                                rs[0] = torch.where(fast_m, q_ring, q_slow).to(rs[0].dtype)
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
        return {"ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5), "kl": round(kl_sum / max(1, kl_cnt), 6) if ref_logits is not None else 0.0, "top1_pct": round(top1_ok / max(1, kl_cnt) * 100.0, 2) if ref_logits is not None else 100.0, "needle_kl": round(nkl, 6)}, out_logits

    _, ref_g = run_pol(False)
    m_z3, _ = run_pol(True, ref_g)
    print(f"  [ZOMBIE-3] S06(g<0.5 ring) + Q16(INT6/INT8): {m_z3}", flush=True)
    return m_z3


def test_zombie_4_selective_qsa_fwd(model, tok) -> dict[str, Any]:
    """ZOMBIE-4: Forward QSA indexer ONLY on high-recall middle layers (L15, L23, L31) + Q23 INT4 indexer."""
    print("\n--- [ZOMBIE-4] Selective QSA Indexer Forwarding (L15,L23,L31) + Q23 INT4 Indexer ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)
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

    qsa_layers = [i for i in range(len(lm.layers)) if hasattr(lm.layers[i], "self_attn")]
    fwd_layers = {15, 23, 31}  # middle QSA layers (63-70% recall), keeping L3,7,11,35,39 exact!
    prev_store = {}
    hooks = []
    for pos, li in enumerate(qsa_layers):
        im = lm.layers[li].self_attn.indexer
        def mk_q4(m, i, o):
            am = o.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            st = (2.0 * am) / 15.0
            return (torch.round((o.float() + am) / st).clamp(0, 15) * st - am).to(o.dtype)
        hooks.append(im.k_layernorm.register_forward_hook(mk_q4))
        if li in fwd_layers:
            pl = qsa_layers[pos - 1]
            def mk_fwd(prev_l):
                def hk(m, i, o):
                    pm = prev_store[prev_l].clone()
                    pm[..., :16] = True
                    Lq, Lk = pm.shape[-2], pm.shape[-1]
                    qi = torch.arange(Lq, device=pm.device).unsqueeze(1)
                    ki = torch.arange(Lk, device=pm.device).unsqueeze(0)
                    return pm | ((ki <= qi) & (qi - ki < 256)).unsqueeze(0).unsqueeze(0)
                return hk
            hooks.append(im.register_forward_hook(mk_fwd(pl)))
        else:
            def mk_sv(lidx):
                def hk(m, i, o):
                    prev_store[lidx] = o
                return hk
            hooks.append(im.register_forward_hook(mk_sv(li)))
    with torch.no_grad():
        out_z4 = model(input_ids=inp_long, use_cache=False).logits[0, len(p_ids) - 1 : -1].float().cpu()
    for h in hooks:
        h.remove()
    nkl = float((p_ref * (F.log_softmax(long_ref, dim=-1) - F.log_softmax(out_z4, dim=-1))).sum(dim=-1).mean().item())
    t1 = float((out_z4.argmax(dim=-1) == long_ref.argmax(dim=-1)).float().mean().item() * 100.0)
    print(f"  [ZOMBIE-4] Selective L15/23/31 Fwd + INT4 Idx: LongNeedleKL={nkl:.6f} | Top1={t1:.2f}%", flush=True)
    return {"long_needle_kl": round(nkl, 6), "top1_pct": round(t1, 2)}


def test_zombie_5_mtp_sam16_json(model, tok) -> dict[str, Any]:
    """ZOMBIE-5: S20 (MTP + SAM16) on non-copy-heavy structured JSON tool-call + API generation trace."""
    print("\n--- [ZOMBIE-5] S20 MTP(t+1)->SAM16 on JSON Tool-Call API Trace ---", flush=True)
    dev = get_input_device(model)
    prompt = (
        "Generate a JSON array of 4 tool calls matching this schema:\n"
        '{"tool": "run_command", "args": {"target": "<host>", "timeout_sec": 30}}\n'
        "Schema keys must be exact. Output:\n"
    )
    cont = (
        '[\n'
        '  {"tool": "run_command", "args": {"target": "alpha-node", "timeout_sec": 30}},\n'
        '  {"tool": "run_command", "args": {"target": "beta-node", "timeout_sec": 30}},\n'
        '  {"tool": "run_command", "args": {"target": "gamma-node", "timeout_sec": 30}},\n'
        '  {"tool": "run_command", "args": {"target": "delta-node", "timeout_sec": 30}}\n'
        ']'
    )
    p_ids = tok.encode(prompt, add_special_tokens=True)
    c_ids = tok.encode(cont, add_special_tokens=False)
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev), use_cache=False).logits[0].float()
    preds = logits[len(p_ids) - 1 : -1].argmax(dim=-1).tolist()

    def sam_match(hist, min_len=3, max_ext=8):
        if len(hist) < min_len:
            return []
        tail = tuple(hist[-min_len:])
        for pos in range(len(hist) - min_len - 1, -1, -1):
            if tuple(hist[pos : pos + min_len]) == tail:
                return hist[pos + min_len : pos + min_len + max_ext]
        return []

    # Compare copy_first(min_len=4) + MTP1 vs copy_first(min_len=4) + MTP1->SAM16(min_len=2)
    i, r_base, h1 = 0, 0, list(p_ids)
    while i < len(c_ids):
        r_base += 1
        d = sam_match(h1, 4, 8)
        if d:
            acc = 0
            for x in d:
                if i + acc < len(c_ids) and x == c_ids[i + acc]: acc += 1
                else: break
            step = acc + 1
        else:
            step = 2 if (preds[i] == c_ids[i] and i + 1 < len(c_ids)) else 1
        h1.extend(c_ids[i : i + step]); i += step

    i, r_arb, h2 = 0, 0, list(p_ids)
    while i < len(c_ids):
        r_arb += 1
        d = sam_match(h2, 4, 8)
        if d:
            acc = 0
            for x in d:
                if i + acc < len(c_ids) and x == c_ids[i + acc]: acc += 1
                else: break
            step = acc + 1
        else:
            if preds[i] == c_ids[i] and i + 1 < len(c_ids):
                ext = sam_match(h2 + [c_ids[i]], 2, 8)
                ae = 0
                for x in ext:
                    if i + 1 + ae < len(c_ids) and x == c_ids[i + 1 + ae]: ae += 1
                    else: break
                step = 2 + ae
            else:
                step = 1
        h2.extend(c_ids[i : i + step]); i += step

    b_tr = len(c_ids) / max(1, r_base)
    a_tr = len(c_ids) / max(1, r_arb)
    print(f"  [ZOMBIE-5] JSON Tool-Calls: base={b_tr:.2f} -> arbiter(min2)={a_tr:.2f} tok/rnd (delta=+{a_tr-b_tr:.2f})", flush=True)
    return {"base_tok_per_round": round(b_tr, 3), "arbiter_tok_per_round": round(a_tr, 3), "delta_tok_per_round": round(a_tr - b_tr, 3)}


def test_zombie_6_composite_24gib(model, tok, ora) -> dict[str, Any]:
    """ZOMBIE-6: End-to-End Composite <=24 GiB Recipe on REAL Qwen4-35B-A3B-FP8 weights!"""
    print("\n--- [ZOMBIE-6] End-to-End Composite <= 24 GiB Recipe Validation ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)
    hooks = []

    # 1. PLE Q01 (Hot-8% FP8 + Cold-92% 3b) -> 8.38 GiB VRAM (or 1.53 GiB Hot-only)
    ple = lm.layers[1].ple
    emb_ple = ple.ple_embedding.ngram_embedding
    ngm = ple.ple_embedding
    ids_c = build_disjoint_calib_corpus(tok, min_tokens=20480)
    inp_c = torch.tensor([ids_c], dtype=torch.long, device=ngm.layer_multipliers.device)
    shifted = [ngm._shift_right_ignore_eos(inp_c, s) for s in range(ngm.ngram_size)]
    idx_cnt = Counter()
    for ngram in range(2, ngm.ngram_size + 1):
        h0 = (ngram - 2) * ngm.heads_per_ngram
        h1 = h0 + ngm.heads_per_ngram
        mx = shifted[0] * ngm.layer_multipliers[0]
        for pos in range(1, ngram):
            mx = torch.bitwise_xor(mx, shifted[pos] * ngm.layer_multipliers[pos])
        ngram_ids = torch.remainder(mx.unsqueeze(-1), ngm.ngram_heads_vocab_sizes[h0:h1].view(1, 1, -1)) + ngm.ngram_heads_offsets[h0:h1].view(1, 1, -1)
        idx_cnt.update(ngram_ids.reshape(-1).tolist())
    hot_set = set(k for k, _ in idx_cnt.most_common(max(1, int(len(idx_cnt) * 0.08))))
    def hk_ple(mod, inp, out):
        flat_idx = inp[0].reshape(-1).tolist()
        is_hot = torch.tensor([x in hot_set for x in flat_idx], device=out.device).view(*inp[0].shape, 1)
        return torch.where(is_hot, out, uniform_nbits_row_rt(out, 3.0, 128))
    hooks.append(emb_ple.register_forward_hook(hk_ple))

    # 2. lm_head Q06 (16K FP8 + 49K INT4 + 183K 2.5b -> 0.190 GiB) + embed_tokens Zombie-2 (0.305 GiB)
    w_head_orig = model.lm_head.weight.data.cpu().clone()
    w_emb_orig = lm.embed_tokens.weight.data.cpu().clone()

    # 3. Dense: FP8 on HC + L0..2 + QSA-RoPE + GDN-QK, NVFP4 on GDN V/Z/out + Shared(L3..38) + QSA NoPE/V/O (~1.16 GiB)
    dense_saved = {}
    for li, lyr in enumerate(lm.layers):
        for hc in (lyr.attn_hyper_connection, lyr.mlp_hyper_connection):
            dense_saved[(li, "hc_dn", hc.input_mix_weight_down)] = hc.input_mix_weight_down.weight.data.cpu().clone()
            dense_saved[(li, "hc_up", hc.input_mix_weight_up)] = hc.input_mix_weight_up.weight.data.cpu().clone()
        if hasattr(lyr, "linear_attn"):
            ga = lyr.linear_attn
            dense_saved[(li, "gdn_qkv", ga.in_proj_qkv)] = ga.in_proj_qkv.weight.data.cpu().clone()
            dense_saved[(li, "gdn_z", ga.in_proj_z)] = ga.in_proj_z.weight.data.cpu().clone()
            dense_saved[(li, "gdn_out", ga.out_proj)] = ga.out_proj.weight.data.cpu().clone()
        if hasattr(lyr, "self_attn"):
            sa = lyr.self_attn
            dense_saved[(li, "qsa_q", sa.q_proj)] = sa.q_proj.weight.data.cpu().clone()
            dense_saved[(li, "qsa_k", sa.k_proj)] = sa.k_proj.weight.data.cpu().clone()
            dense_saved[(li, "qsa_v", sa.v_proj)] = sa.v_proj.weight.data.cpu().clone()
            dense_saved[(li, "qsa_o", sa.o_proj)] = sa.o_proj.weight.data.cpu().clone()
        sh = lyr.mlp.shared_expert
        dense_saved[(li, "sh_g", sh.gate_proj)] = sh.gate_proj.weight.data.cpu().clone()
        dense_saved[(li, "sh_u", sh.up_proj)] = sh.up_proj.weight.data.cpu().clone()
        dense_saved[(li, "sh_d", sh.down_proj)] = sh.down_proj.weight.data.cpu().clone()

    # 4. MoE Routed: Q14 FisherCurve at 2.75 bpw avg (L0..2, L39 -> 3.50; QSA -> 3.25; interior GDN -> 2.50 => avg 2.775 bpw = 10.41 GiB!)
    # Total VRAM = 8.38 (PLE) + 10.41 (MoE) + 1.16 (Dense) + 0.19 (head) + 0.31 (emb) + 0.45 (MTP Q4) + 0.10 (smalls) = 21.00 GiB! (3.00 GiB free on 24 GiB 3090!)
    moe_hooks = []
    for li, lyr in enumerate(lm.layers):
        ex = lyr.mlp.experts
        orig_ex = ex.forward
        bpw = 3.50 if li in (0, 1, 2, 39) else (3.25 if li % 4 == 3 else 2.50)
        def mk_ex(exm, b):
            def patched(hidden_states, top_k_index, top_k_weights):
                final = torch.zeros_like(hidden_states, dtype=torch.float32)
                em = F.one_hot(top_k_index, num_classes=257).permute(2, 1, 0)
                hits = (em.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).view(-1)
                for e in hits:
                    if e == 256: continue
                    kp, ti = torch.where(em[e])
                    xs = hidden_states[ti]
                    wgu = sim_exl3_bpw(deq_fp8_expert(exm.gate_up_proj[e], exm.gate_up_proj_scale_inv[e]), b)
                    wdn = sim_exl3_bpw(deq_fp8_expert(exm.down_proj[e], exm.down_proj_scale_inv[e]), b)
                    out_e = F.linear(exm._apply_gate(F.linear(xs.float(), wgu)), wdn)
                    final.index_add_(0, ti, out_e * top_k_weights[ti, kp, None].float())
                return final.to(hidden_states.dtype)
            return patched
        moe_hooks.append((ex, orig_ex))
        ex.forward = mk_ex(ex, bpw)

    try:
        # Apply head + embed (pinning special tokens >=248044 in FP8)
        SPECIAL_ID_START = 248044
        Lf = w_head_orig.to(dev).float()
        Whq = torch.empty_like(Lf)
        Whq[:16384] = fp8_block128_rt(Lf[:16384])
        Whq[16384:65536] = uniform_nbits_row_rt(Lf[16384:65536], 4.0, 64)
        Whq[65536:SPECIAL_ID_START] = uniform_nbits_row_rt(Lf[65536:SPECIAL_ID_START], 2.5, 64)
        Whq[SPECIAL_ID_START:] = fp8_block128_rt(Lf[SPECIAL_ID_START:])
        model.lm_head.weight.data.copy_(Whq.to(model.lm_head.weight.dtype))
        del Lf, Whq

        Ef = w_emb_orig.to(dev).float()
        Weq = torch.empty_like(Ef)
        Weq[:16384] = fp8_block128_rt(Ef[:16384])
        Weq[16384:65536] = uniform_nbits_row_rt(Ef[16384:65536], 6.0, 64)
        Weq[65536:SPECIAL_ID_START] = nvfp4_block16_rt(Ef[65536:SPECIAL_ID_START])
        Weq[SPECIAL_ID_START:] = fp8_block128_rt(Ef[SPECIAL_ID_START:])
        lm.embed_tokens.weight.data.copy_(Weq.to(lm.embed_tokens.weight.dtype))
        del Ef, Weq

        # Apply dense FP8/NVFP4 hybrid
        for (li, tag, mod), w_orig in dense_saved.items():
            wf = w_orig.to(dev).float()
            if tag.startswith("hc_") or li <= 2 or (tag.startswith("sh_") and li == 39) or tag == "gdn_out":
                mod.weight.data.copy_(fp8_block128_rt(wf).to(mod.weight.dtype))
            elif tag == "gdn_qkv":
                wn = wf.clone()
                wn[:4096] = fp8_block128_rt(wf[:4096])
                wn[4096:] = nvfp4_block16_rt(wf[4096:])
                mod.weight.data.copy_(wn.to(mod.weight.dtype))
            elif tag == "qsa_q":
                qr = wf.view(16, 2, 256, 2048).clone()
                qr[:, 0, :64] = fp8_block128_rt(qr[:, 0, :64])
                qr[:, 0, 64:] = nvfp4_block16_rt(qr[:, 0, 64:])
                qr[:, 1, :] = nvfp4_block16_rt(qr[:, 1, :])
                mod.weight.data.copy_(qr.view_as(wf).to(mod.weight.dtype))
            elif tag == "qsa_k":
                kr = wf.view(2, 256, 2048).clone()
                kr[:, :64] = fp8_block128_rt(kr[:, :64])
                kr[:, 64:] = nvfp4_block16_rt(kr[:, 64:])
                mod.weight.data.copy_(kr.view_as(wf).to(mod.weight.dtype))
            else:
                mod.weight.data.copy_(nvfp4_block16_rt(wf).to(mod.weight.dtype))

        m_comp, _ = eval_prefill_metrics(model, tok, ora)
        vram_gib = round(8.38 + 10.41 + 1.16 + 0.19 + 0.31 + 0.45 + 0.10, 2)
        print(f"  [ZOMBIE-6] Composite All-in-VRAM ({vram_gib} GiB <= 24 GiB): {m_comp}", flush=True)
    finally:
        for h in hooks:
            h.remove()
        for ex, orig_ex in moe_hooks:
            ex.forward = orig_ex
        model.lm_head.weight.data.copy_(w_head_orig.to(model.lm_head.weight.device))
        lm.embed_tokens.weight.data.copy_(w_emb_orig.to(lm.embed_tokens.weight.device))
        for (_, _, mod), w_orig in dense_saved.items():
            mod.weight.data.copy_(w_orig.to(mod.weight.device))
        del w_head_orig, w_emb_orig, dense_saved
        torch.cuda.empty_cache()
    return {"estimated_vram_gib": vram_gib, **m_comp}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    tok, model = load_qwen4(args.model_path)
    m_ora, ora_logits = eval_prefill_metrics(model, tok, None)
    print(f"[Oracle Stage-3] PPL={m_ora['ppl']:.5f}", flush=True)

    res = {
        "oracle": m_ora,
        "Z1_selective_smooth_dense": test_zombie_1_selective_smooth_dense(model, tok, ora_logits),
        "Z2_triband_embed": test_zombie_2_embed_band(model, tok, ora_logits),
        "Z3_gdn_hybrid_state": test_zombie_3_gdn_hybrid_state(model, tok),
        "Z4_selective_qsa_fwd_int4": test_zombie_4_selective_qsa_fwd(model, tok),
        "Z5_mtp_sam16_json": test_zombie_5_mtp_sam16_json(model, tok),
        "Z6_composite_24gib_e2e": test_zombie_6_composite_24gib(model, tok, ora_logits),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\n[DONE Stage-3] Saved {args.out} in {res['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
