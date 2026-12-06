#!/usr/bin/env python3
"""
Stage-2 Run 1: Real-Weights Spectrum, Sparsity, Recall, and Quality Kill-Tests
on Qwen/Qwen4-35B-A3B-FP8 (server1 GPU 1 under gpu1.lock) for:
  FR-B1-S02, S03, S04, S06, S08, S11, S12, S13, S17, S18, S19, S20, S25(KL).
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
        out = F.linear(x_in.to(input.dtype), w_dq.to(input.dtype), bias)
        return out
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
            print(f"[Load] {model_path} via {cls.__name__}", flush=True)
            break
        except Exception:
            pass
    if model is None:
        from transformers.models.qwen4_exp import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration
        cfg_path = os.path.join(model_path, "config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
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
        print(f"[Load] {model_path} via Qwen4ExpForConditionalGeneration (qwen4_moe->qwen4_exp)", flush=True)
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


def eval_prefill_metrics(
    model: nn.Module,
    tok: Any,
    oracle_logits: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    dev = get_input_device(model)
    out_logits: dict[str, torch.Tensor] = {}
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


def get_lm(model: nn.Module):
    return model.model.language_model if hasattr(model, "model") and hasattr(model.model, "language_model") else model.model


def test_s02_hc_stream_folding(model: nn.Module, tok: Any, ora: dict) -> dict[str, Any]:
    print("\n--- [FR-B1-S02] HC 4-Stream Spectral Mode Folding ---", flush=True)
    lm = get_lm(model)
    ratios = []
    handles = []

    def make_hook(li: int, fold_rank: int | None):
        def hook(mod, inp):
            x = inp[0]  # [B, L, 8192]
            b, s, d8 = x.shape
            xs = x.view(b * s, 4, d8 // 4).float()
            # Measure singular values across the 4 streams
            if fold_rank is None:
                # SVD of [BL, 4, 2048] -> singular values per token? No, across batch*seq or per token
                _, sv, _ = torch.linalg.svd(xs, full_matrices=False)  # [BL, 4]
                r31 = (sv[:, 2] / sv[:, 0].clamp_min(1e-8)).mean().item()
                ratios.append(r31)
                return None
            else:
                u, sv, vh = torch.linalg.svd(xs, full_matrices=False)
                xr = (u[:, :, :fold_rank] * sv[:, :fold_rank].unsqueeze(1)) @ vh[:, :fold_rank, :]
                return (xr.reshape(b, s, d8).to(x.dtype),)
        return hook

    # 1. Measure spectrum on interior GDN blocks
    for li, layer in enumerate(lm.layers):
        if li not in (0, 39) and (li % 4 != 3):
            handles.append(layer.attn_hyper_connection.register_forward_pre_hook(make_hook(li, None)))
            handles.append(layer.mlp_hyper_connection.register_forward_pre_hook(make_hook(li, None)))
    eval_prefill_metrics(model, tok, ora)
    for h in handles:
        h.remove()
    handles.clear()
    mean_s3_s1 = sum(ratios) / max(1, len(ratios))
    print(f"  [S02] Interior GDN mean sigma_3 / sigma_1 = {mean_s3_s1:.4f}", flush=True)

    res = {"mean_sigma3_over_sigma1": round(mean_s3_s1, 4)}
    for r in (2, 3):
        for li, layer in enumerate(lm.layers):
            if li not in (0, 39) and (li % 4 != 3):
                handles.append(layer.attn_hyper_connection.register_forward_pre_hook(make_hook(li, r)))
                handles.append(layer.mlp_hyper_connection.register_forward_pre_hook(make_hook(li, r)))
        m, _ = eval_prefill_metrics(model, tok, ora)
        for h in handles:
            h.remove()
        handles.clear()
        res[f"rank_{r}"] = m
        print(f"  [S02] rank={r}: {m}", flush=True)
    return res


def test_s03_hc_wdown_svd(model: nn.Module, tok: Any, ora: dict) -> dict[str, Any]:
    print("\n--- [FR-B1-S03] HC input_mix_weight_down SVD Rank Reduction ---", flush=True)
    lm = get_lm(model)
    hc_mods = []
    for name, mod in lm.named_modules():
        if hasattr(mod, "input_mix_weight_down") and hasattr(mod, "input_mix_weight_up"):
            hc_mods.append((name, mod))
    saved = {
        n: (m.input_mix_weight_down.weight.data.cpu().clone(), m.input_mix_weight_up.weight.data.cpu().clone())
        for n, m in hc_mods
    }
    res = {"n_hc_blocks": len(hc_mods)}
    try:
        for r in (32, 64, 96, 128):
            for n, m in hc_mods:
                wd_orig, wu_orig = saved[n]
                wd = wd_orig.to(m.input_mix_weight_down.weight.device).float()  # [256, 8192]
                wu = wu_orig.to(m.input_mix_weight_up.weight.device).float()    # [8192, 256]
                # Low-rank SVD of product W_eff = wu @ wd [8192, 8192] via QR or direct SVD of wd
                u, s, vh = torch.linalg.svd(wd, full_matrices=False)  # u:[256,256], s:[256], vh:[256,8192]
                wd_r = (torch.diag(s[:r]) @ vh[:r, :])                # [r, 8192]
                # Reconstruct exact rank-r projection back into [256, 8192] for forward parity
                wd_proj = (u[:, :r] @ wd_r).to(wd_orig.dtype)
                m.input_mix_weight_down.weight.data.copy_(wd_proj)
            m_eval, _ = eval_prefill_metrics(model, tok, ora)
            res[f"rank_{r}"] = m_eval
            print(f"  [S03] rank={r} (all {len(hc_mods)} HC blocks): {m_eval}", flush=True)
    finally:
        for n, m in hc_mods:
            wd_orig, wu_orig = saved[n]
            m.input_mix_weight_down.weight.data.copy_(wd_orig.to(m.input_mix_weight_down.weight.device))
            m.input_mix_weight_up.weight.data.copy_(wu_orig.to(m.input_mix_weight_up.weight.device))
        del saved
        gc.collect()
    return res


def test_s04_safe_topk_head(model: nn.Module, tok: Any) -> dict[str, Any]:
    print("\n--- [FR-B1-S04] SAFE-TOPK-HEAD Cauchy-Schwarz Exact Prune ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)
    lm_head = model.lm_head
    W = lm_head.weight.data.to(dev).float()  # [248320, 2048]
    # Collect final hidden states before lm_head
    h_list = []
    def hook(mod, inp):
        h_list.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float())
    hd = lm_head.register_forward_pre_hook(hook)
    with torch.no_grad():
        for _, prompt, cont in EVAL_ITEMS:
            ids = tok.encode(prompt + cont, add_special_tokens=True)
            model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
    hd.remove()
    H = torch.cat(h_list, dim=0)  # [N, 2048]
    # Energy-based column permutation across K=2048
    col_energy = (H * H).mean(dim=0)
    perm = torch.argsort(col_energy, descending=True)
    Wp = W[:, perm]
    Hp = H[:, perm]
    res = {}
    for k1 in (256, 512, 768):
        W1, W2 = Wp[:, :k1], Wp[:, k1:]
        H1, H2 = Hp[:, :k1], Hp[:, k1:]
        tau = torch.linalg.norm(W2, dim=1)  # [V]
        rx = torch.linalg.norm(H2, dim=1, keepdim=True)  # [N, 1]
        s1 = H1 @ W1.T  # [N, V]
        lb = s1 - rx * tau.unsqueeze(0)
        ub = s1 + rx * tau.unsqueeze(0)
        lmax = lb.max(dim=1, keepdim=True).values
        survive = ub >= lmax
        prune_pct = float((~survive).float().mean().item() * 100.0)
        # Verify 100% exact argmax match
        full_argmax = (Hp @ Wp.T).argmax(dim=1)
        # Masked argmax over surviving rows
        full_scores = Hp @ Wp.T
        masked_scores = torch.where(survive, full_scores, torch.full_like(full_scores, -1e9))
        pruned_argmax = masked_scores.argmax(dim=1)
        exact_pct = float((full_argmax == pruned_argmax).float().mean().item() * 100.0)
        res[f"k1_{k1}"] = {"prune_pct": round(prune_pct, 2), "exact_argmax_pct": round(exact_pct, 2), "n_tokens": int(H.shape[0])}
        print(f"  [S04] K1={k1}: prune={prune_pct:.2f}% | exact_argmax={exact_pct:.2f}%", flush=True)
    del W, Wp, H, Hp
    torch.cuda.empty_cache()
    return res


def test_s06_s08_gdn_spectrum_and_replay(model: nn.Module, tok: Any) -> dict[str, Any]:
    print("\n--- [FR-B1-S06 & S08] GDN Decay Spectrum + SVD Energy + State Replay ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)
    test_items = [EVAL_ITEMS[0], EVAL_ITEMS[2], EVAL_ITEMS[4]]

    # 1. Hook GDN inputs to measure actual g_hv = exp(-exp(A_log) * softplus(a + dt_bias))
    g_vals = []
    g_handles = []
    for li, layer in enumerate(lm.layers):
        if hasattr(layer, "linear_attn"):
            ga = layer.linear_attn
            def make_g_hook(gdn_mod):
                def hk(mod, inp, out):
                    # a = out [B, L, 32]
                    a = out.float()
                    g = torch.exp(-torch.exp(gdn_mod.A_log.float()) * F.softplus(a + gdn_mod.dt_bias.float()))
                    g_vals.append(g.reshape(-1, g.shape[-1]).detach().cpu())
                return hk
            g_handles.append(ga.in_proj_a.register_forward_hook(make_g_hook(ga)))

    # Run reference cached decode for FP32 GDN state
    def run_gdn_cached(policy: str, tau: float = 0.65, rank: int = 24, ref_logits=None):
        sv_energies = []
        out_logits = {}
        nll_sum, tok_cnt = 0.0, 0
        kl_sum, top1_ok, kl_cnt = 0.0, 0, 0
        needle_kl = 0.0

        def apply_policy(past, collect_sv: bool):
            if past is None:
                return
            for li, lcache in enumerate(past.layers):
                rstates = getattr(lcache, "recurrent_states", None)
                if rstates is not None and len(rstates) > 0 and rstates[0] is not None:
                    st = rstates[0]  # [B, 32, 128, 128]
                    if collect_sv:
                        _, sv, _ = torch.linalg.svd(st[0].float(), full_matrices=False)  # [32, 128]
                        e_tot = (sv * sv).sum(dim=-1).clamp_min(1e-12)
                        e16 = (sv[:, :16] ** 2).sum(dim=-1) / e_tot
                        e24 = (sv[:, :24] ** 2).sum(dim=-1) / e_tot
                        e32 = (sv[:, :32] ** 2).sum(dim=-1) / e_tot
                        sv_energies.append((float(e16.mean()), float(e24.mean()), float(e32.mean())))
                    if policy == "fp32":
                        continue
                    elif policy == "lowrank":
                        u, sv, vh = torch.linalg.svd(st.float(), full_matrices=False)
                        r_st = (u[..., :rank] * sv[..., :rank].unsqueeze(-2)) @ vh[..., :rank, :]
                        rstates[0] = r_st.to(st.dtype)
                    elif policy == "fast_zero_slow_int8":
                        # Zero fast-forgetting heads (simulating finite ring error ceiling) & INT8 slow heads
                        gdn_mod = lm.layers[li].linear_attn
                        # Mean decay per head from bias alone as proxy or exact recorded g_hv
                        g_mean_h = head_g_mean[li].to(st.device)  # [32]
                        fast_mask = (g_mean_h < tau).view(1, -1, 1, 1)
                        # Fast heads: keep rank-4 / or decay-window proxy (here INT4 + rank-8 or zero test)
                        sf = st.float()
                        amax = sf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
                        # INT8 for slow
                        q8 = torch.round(sf / (amax / 127.0)).clamp(-127.0, 127.0) * (amax / 127.0)
                        # Fast heads: low-rank r=8 proxy of finite W=16 ring
                        u, sv, vh = torch.linalg.svd(sf, full_matrices=False)
                        qfast = (u[..., :8] * sv[..., :8].unsqueeze(-2)) @ vh[..., :8, :]
                        rstates[0] = torch.where(fast_mask, qfast, q8).to(st.dtype)

        with torch.no_grad():
            for name, prompt, cont in test_items:
                p_ids = tok.encode(prompt, add_special_tokens=True)
                c_ids = tok.encode(cont, add_special_tokens=False)
                past = None
                for i in range(0, len(p_ids), 128):
                    sub = torch.tensor([p_ids[i : i + 128]], dtype=torch.long, device=dev)
                    out = model(input_ids=sub, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    apply_policy(past, collect_sv=(policy == "fp32" and i + 128 >= len(p_ids)))
                preds = [out.logits[0, -1:].float()]
                chunk_k = 8
                for i in range(0, len(c_ids) - 1, chunk_k):
                    sub = torch.tensor([c_ids[i : min(len(c_ids) - 1, i + chunk_k)]], dtype=torch.long, device=dev)
                    out = model(input_ids=sub, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    apply_policy(past, collect_sv=False)
                    preds.append(out.logits[0].float())
                pred = torch.cat(preds, dim=0)[: len(c_ids)]
                tgt = torch.tensor(c_ids, dtype=torch.long, device=pred.device)
                nll_sum += float(F.cross_entropy(pred, tgt, reduction="sum").item())
                tok_cnt += int(tgt.numel())
                if ref_logits is None:
                    out_logits[name] = pred.cpu()
                else:
                    ref = ref_logits[name].to(pred.device)
                    p_ref = F.softmax(ref, dim=-1)
                    kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                    kl_sum += float(kl.sum().item())
                    top1_ok += int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                    kl_cnt += int(kl.numel())
                    if name == "needle_1k":
                        needle_kl = float(kl.mean().item())
                del past
                torch.cuda.empty_cache()
        m = {
            "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
            "kl": round(kl_sum / max(1, kl_cnt), 6) if ref_logits is not None else 0.0,
            "top1_pct": round(top1_ok / max(1, kl_cnt) * 100.0, 2) if ref_logits is not None else 100.0,
            "needle_kl": round(needle_kl, 6),
        }
        return m, out_logits, sv_energies

    m_ref, ref_logits, sv_e = run_gdn_cached("fp32")
    for h in g_handles:
        h.remove()
    # Reshape g_vals per layer: 30 GDN layers
    g_cat = torch.cat(g_vals, dim=0)  # [N_calls * tokens, 32]
    # Compute per-layer mean g_hv by running one prefill pass
    head_g_mean = {}
    idx_ptr = 0
    # Re-capture cleanly on 1 prompt for exact per-layer map
    g_per_layer = {}
    gh2 = []
    for li, layer in enumerate(lm.layers):
        if hasattr(layer, "linear_attn"):
            ga = layer.linear_attn
            def mk(lidx, gmod):
                def hk(mod, inp, out):
                    a = out.float()
                    g = torch.exp(-torch.exp(gmod.A_log.float()) * F.softplus(a + gmod.dt_bias.float()))
                    g_per_layer.setdefault(lidx, []).append(g.reshape(-1, g.shape[-1]).mean(dim=0).cpu())
                return hk
            gh2.append(ga.in_proj_a.register_forward_hook(mk(li, ga)))
    eval_prefill_metrics(model, tok, None)
    for h in gh2:
        h.remove()
    for li, lst in g_per_layer.items():
        head_g_mean[li] = torch.stack(lst, dim=0).mean(dim=0)
    all_g = torch.cat([head_g_mean[li] for li in sorted(head_g_mean)], dim=0)  # [960]
    frac_lt_05 = float((all_g < 0.50).float().mean().item() * 100.0)
    frac_lt_07 = float((all_g < 0.70).float().mean().item() * 100.0)
    e16_m = sum(x[0] for x in sv_e) / max(1, len(sv_e))
    e24_m = sum(x[1] for x in sv_e) / max(1, len(sv_e))
    e32_m = sum(x[2] for x in sv_e) / max(1, len(sv_e))
    print(f"  [S06] 960 GDN V-heads: g<0.50={frac_lt_05:.1f}%, g<0.70={frac_lt_07:.1f}%, mean_g={float(all_g.mean()):.3f}", flush=True)
    print(f"  [S08] 960 GDN state Frobenius energy: top16={e16_m*100:.2f}%, top24={e24_m*100:.2f}%, top32={e32_m*100:.2f}%", flush=True)

    s06_res = {"frac_g_lt_050_pct": round(frac_lt_05, 1), "frac_g_lt_070_pct": round(frac_lt_07, 1), "mean_g": round(float(all_g.mean()), 4)}
    for tau in (0.50, 0.65, 0.75):
        m, _, _ = run_gdn_cached("fast_zero_slow_int8", tau=tau, ref_logits=ref_logits)
        s06_res[f"tau_{tau}"] = m
        print(f"  [S06] tau={tau}: {m}", flush=True)

    s08_res = {"energy_top16_pct": round(e16_m * 100, 2), "energy_top24_pct": round(e24_m * 100, 2), "energy_top32_pct": round(e32_m * 100, 2)}
    for r in (16, 24, 32, 48):
        m, _, _ = run_gdn_cached("lowrank", rank=r, ref_logits=ref_logits)
        s08_res[f"rank_{r}"] = m
        print(f"  [S08] rank={r}: {m}", flush=True)
    return {"s06": s06_res, "s08": s08_res}


def test_s11_s12_s13_qsa(model: nn.Module, tok: Any, ora: dict) -> dict[str, Any]:
    print("\n--- [FR-B1-S11, S12, S13] QSA Cross-Layer Recall, Hot/Cold KV, 75% NoPE Cascade ---", flush=True)
    lm = get_lm(model)
    dev = get_input_device(model)
    qsa_layers = [i for i in range(len(lm.layers)) if hasattr(lm.layers[i], "self_attn")]
    # S11: Capture indexer selected_token_mask on needle_1k + code_topo (~1.5K tokens)
    # Build a 3500-token prompt to exceed indexer_budget=2048 so indexer actually selects top-2048!
    long_prompt = "\n".join(
        [f"Record {i:04d}: voltage=12.{i%9}V temp=4{i%8}C hash=0x{(i*7919)&0xFFFF:04X} status=OK." for i in range(1, 140)]
        + ["CRITICAL RECORD: The exact secret passkey is QWEN4-KEY-88412-ZULU."]
        + [f"Record {i:04d}: voltage=12.{i%9}V temp=4{i%8}C hash=0x{(i*7919)&0xFFFF:04X} status=OK." for i in range(140, 280)]
    ) + "\nQuestion: What is the exact secret passkey?\nAnswer:"
    long_cont = " The exact secret passkey is QWEN4-KEY-88412-ZULU."
    p_ids = tok.encode(long_prompt, add_special_tokens=True)
    full_ids = tok.encode(long_prompt + long_cont, add_special_tokens=True)
    print(f"  [QSA] Long Needle prompt length = {len(full_ids)} tokens (> 2048 budget)", flush=True)

    inp_long = torch.tensor([full_ids], dtype=torch.long, device=dev)
    with torch.no_grad():
        long_ref = model(input_ids=inp_long, use_cache=False).logits[0, len(p_ids) - 1 : -1].float().cpu()

    masks = {}
    handles = []
    for li in qsa_layers:
        idx_mod = lm.layers[li].self_attn.indexer
        def mk_idx(lidx):
            def hk(mod, inp, out):
                # out: [B, 1, L, L] bool mask; take last 10 queries
                masks[lidx] = out[0, 0, -10:].detach().cpu()
            return hk
        handles.append(idx_mod.register_forward_hook(mk_idx(li)))
    with torch.no_grad():
        model(input_ids=inp_long, use_cache=False)
    for h in handles:
        h.remove()
    handles.clear()

    recalls = []
    for k in range(len(qsa_layers) - 1):
        l_prev, l_next = qsa_layers[k], qsa_layers[k + 1]
        m_prev, m_next = masks[l_prev], masks[l_next]
        inter = (m_prev & m_next).sum(dim=-1).float()
        union_denom = m_next.sum(dim=-1).float().clamp_min(1.0)
        rec = float((inter / union_denom).mean().item() * 100.0)
        recalls.append(rec)
    mean_rec = sum(recalls) / max(1, len(recalls))
    print(f"  [S11] Adjacent QSA Recall@2048 = {mean_rec:.2f}% (per-pair: {[round(r,1) for r in recalls]})", flush=True)

    # Test S11 forwarding on alternating QSA layers (L7, L15, L23, L31, L39)
    prev_mask_store = {}
    handles = []
    for pos, li in enumerate(qsa_layers):
        idx_mod = lm.layers[li].self_attn.indexer
        if pos % 2 == 0:
            def mk_save(lidx):
                def hk(mod, inp, out):
                    prev_mask_store[lidx] = out
                return hk
            handles.append(idx_mod.register_forward_hook(mk_save(li)))
        else:
            prev_li = qsa_layers[pos - 1]
            def mk_fwd(pl):
                def hk(mod, inp, out):
                    # Reuse previous QSA layer mask + recent 256 local window + sink 16
                    pm = prev_mask_store[pl].clone()
                    L_q = pm.shape[-2]
                    L_k = pm.shape[-1]
                    pm[..., :16] = True
                    # local window 256
                    q_idx = torch.arange(L_q, device=pm.device).unsqueeze(1)
                    k_idx = torch.arange(L_k, device=pm.device).unsqueeze(0)
                    pm = pm | ((k_idx <= q_idx) & (q_idx - k_idx < 256)).unsqueeze(0).unsqueeze(0)
                    return pm
                return hk
            handles.append(idx_mod.register_forward_hook(mk_fwd(prev_li)))
    with torch.no_grad():
        long_s11 = model(input_ids=inp_long, use_cache=False).logits[0, len(p_ids) - 1 : -1].float().cpu()
    for h in handles:
        h.remove()
    handles.clear()
    p_ref = F.softmax(long_ref, dim=-1)
    s11_nkl = float((p_ref * (F.log_softmax(long_ref, dim=-1) - F.log_softmax(long_s11, dim=-1))).sum(dim=-1).mean().item())
    s11_top1 = float((long_s11.argmax(dim=-1) == long_ref.argmax(dim=-1)).float().mean().item() * 100.0)
    print(f"  [S11] Alternating QSA Forward LongNeedleKL={s11_nkl:.6f} | Top1={s11_top1:.2f}%", flush=True)

    # S12: Hot/Cold 2-bit KV tiering simulation on QSA layers (hook k_proj/v_proj or attention? Hook attn_interface or K/V states!)
    # We hook qsa.k_norm and qsa.v_proj outputs: keep tokens selected by indexer mask (for last query) + sink-64 + recent-256 in FP8, compress rest to 2-bit symmetric per-head!
    def eval_s12(cold_bits: int):
        handles_12 = []
        last_mask = {}
        for li in qsa_layers:
            sa = lm.layers[li].self_attn
            def mk_idx_cap(lidx):
                def hk(mod, inp, out):
                    last_mask[lidx] = out[0, 0, -1]  # [L] bool
                return hk
            handles_12.append(sa.indexer.register_forward_hook(mk_idx_cap(li)))

            def mk_kv_tier(lidx, is_k: bool):
                def hk(mod, inp, out):
                    # out: [B, L, H_kv * 256] or [B, H_kv, L, 256]
                    x = out.float()
                    L_seq = x.shape[1]
                    hot = last_mask[lidx].clone()
                    hot[:64] = True
                    hot[max(0, L_seq - 256) :] = True
                    # Compress cold tokens to cold_bits per-token per-head
                    flat = x.view(x.shape[0], L_seq, -1, 256)
                    amax = flat.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
                    qmax = (1 << (cold_bits - 1)) - 0.5
                    # uniform asymmetric/symmetric 2-bit [-1.5, -0.5, 0.5, 1.5]
                    if cold_bits == 2:
                        step = amax / 1.5
                        q = (torch.round(flat / step - 0.5) + 0.5).clamp(-1.5, 1.5) * step
                    else:
                        step = amax / ((1 << (cold_bits - 1)) - 1)
                        q = torch.round(flat / step).clamp(-(1 << (cold_bits - 1)) + 1, (1 << (cold_bits - 1)) - 1) * step
                    # Hot tokens stay FP8
                    sc8 = 448.0 / amax
                    q8 = (flat * sc8).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() / sc8
                    hot_m = hot.view(1, L_seq, 1, 1).to(flat.device)
                    out_t = torch.where(hot_m, q8, q).view_as(out).to(out.dtype)
                    return out_t
                return hk
            handles_12.append(sa.k_norm.register_forward_hook(mk_kv_tier(li, True)))
            handles_12.append(sa.v_proj.register_forward_hook(mk_kv_tier(li, False)))

        with torch.no_grad():
            logits_12 = model(input_ids=inp_long, use_cache=False).logits[0, len(p_ids) - 1 : -1].float().cpu()
        for h in handles_12:
            h.remove()
        nkl = float((p_ref * (F.log_softmax(long_ref, dim=-1) - F.log_softmax(logits_12, dim=-1))).sum(dim=-1).mean().item())
        t1 = float((logits_12.argmax(dim=-1) == long_ref.argmax(dim=-1)).float().mean().item() * 100.0)
        return {"long_needle_kl": round(nkl, 6), "top1_pct": round(t1, 2)}

    s12_2b = eval_s12(2)
    print(f"  [S12] Hot-FP8 + Cold-2b QSA KV: {s12_2b}", flush=True)

    # S13: 75% NoPE (192/256) Two-Stage Cascade (2048 -> 512 using 64 RoPE + 32 top-SVD NoPE dims)
    # Hook QSA self_attn.q_proj / k_norm to measure softmax mass capture & KL when keeping top-512 of selected 2048 tokens!
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb
    mass_captures = []
    # Precompute SVD basis on NoPE 192 dims of k_proj per KV head
    nope_bases = {}
    for li in qsa_layers:
        kw = lm.layers[li].self_attn.k_proj.weight.data.float()  # [512, 2048]
        kw_h = kw.view(2, 256, 2048)[:, 64:, :]  # [2, 192, 2048]
        bases = []
        for h_i in range(2):
            u, _, _ = torch.linalg.svd(kw_h[h_i], full_matrices=False)  # [192, 192]
            bases.append(u[:, :32])  # [192, 32]
        nope_bases[li] = torch.stack(bases, dim=0)  # [2, 192, 32]

    def eval_s13(topk_keep: int | None):
        handles_13 = []
        mass_captures.clear()
        for li in qsa_layers:
            sa = lm.layers[li].self_attn
            orig_fwd = sa.forward
            def mk_fwd(smod, lidx, ofwd):
                def patched_fwd(hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
                    selected_token_mask = smod.indexer(hidden_states, position_embeddings, attention_mask, cache)
                    if topk_keep is not None or not mass_captures:
                        pos_emb = tuple(x[:, -hidden_states.shape[1] :, :] for x in position_embeddings)
                        input_shape = hidden_states.shape[:-1]
                        hidden_shape = (*input_shape, -1, smod.head_dim)
                        q_states, gate = torch.chunk(smod.q_proj(hidden_states).view(*input_shape, -1, smod.head_dim * 2), 2, dim=-1)
                        q_states = smod.q_norm(q_states.view(hidden_shape)).transpose(1, 2)  # [B, 16, L, 256]
                        k_states = smod.k_norm(smod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)  # [B, 2, L, 256]
                        q_rot, k_rot = apply_rotary_pos_emb(q_states, k_states, pos_emb[0], pos_emb[1])
                        # Check last 8 queries
                        q_sub = q_rot[0, :, -8:, :]  # [16, 8, 256]
                        k_exp = k_rot[0].repeat_interleave(8, dim=0)  # [16, L, 256]
                        full_scores = torch.matmul(q_sub.float(), k_exp.float().transpose(-1, -2)) * smod.scaling  # [16, 8, L]
                        m_sub = selected_token_mask[0, 0, -8:, :].unsqueeze(0)  # [1, 8, L]
                        full_scores_m = full_scores.masked_fill(~m_sub, -1e9)
                        probs = F.softmax(full_scores_m, dim=-1)
                        # Prefix score: 64 RoPE + 32 NoPE-SVD
                        U32 = nope_bases[lidx].repeat_interleave(8, dim=0).to(q_sub.device)  # [16, 192, 32]
                        qp = torch.cat([q_sub[..., :64].float(), torch.einsum("hql,hlr->hqr", q_sub[..., 64:].float(), U32)], dim=-1)
                        kp = torch.cat([k_exp[..., :64].float(), torch.einsum("hkl,hlr->hkr", k_exp[..., 64:].float(), U32)], dim=-1)
                        pref_scores = torch.matmul(qp, kp.transpose(-1, -2)) * smod.scaling
                        pref_scores_m = pref_scores.masked_fill(~m_sub, -1e9)
                        k_eff = min(topk_keep or 512, pref_scores_m.shape[-1])
                        top_idx = pref_scores_m.topk(k_eff, dim=-1).indices
                        captured = probs.gather(-1, top_idx).sum(dim=-1).mean().item()
                        mass_captures.append(captured)
                        if topk_keep is not None:
                            # Apply cascade mask to ALL queries
                            B_s, _, L_q, L_k = selected_token_mask.shape
                            k_all = min(topk_keep, L_k)
                            q_all_p = torch.cat([q_rot[0, :, :, :64].float(), torch.einsum("hql,hlr->hqr", q_rot[0, :, :, 64:].float(), U32)], dim=-1)
                            k_all_p = torch.cat([k_rot[0].repeat_interleave(8, dim=0)[..., :64].float(), torch.einsum("hkl,hlr->hkr", k_rot[0].repeat_interleave(8, dim=0)[..., 64:].float(), U32)], dim=-1)
                            # Average prefix score across GQA heads per KV group or per-head mask -> use mean across 16 heads for boolean selected_token_mask
                            sc_all = (torch.matmul(q_all_p, k_all_p.transpose(-1, -2)) * smod.scaling).mean(dim=0)  # [L_q, L_k]
                            sc_all = sc_all.masked_fill(~selected_token_mask[0, 0], -1e9)
                            idx_all = sc_all.topk(k_all, dim=-1).indices
                            casc_mask = torch.zeros_like(selected_token_mask)
                            casc_mask[0, 0].scatter_(-1, idx_all, True)
                            casc_mask = casc_mask & selected_token_mask
                            # Temporarily replace attention_mask via combined mask
                            if attention_mask.dtype == torch.bool:
                                am = attention_mask & casc_mask
                            else:
                                am = attention_mask.masked_fill(~casc_mask, torch.finfo(attention_mask.dtype).min)
                            # Run rest of attention without re-running indexer
                            v_states = smod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
                            attn_if = ALL_ATTENTION_FUNCTIONS.get_interface(smod.config._attn_implementation, None)
                            attn_out, attn_w = attn_if(smod, q_rot, k_rot, v_states, am, dropout=0.0, scaling=smod.scaling, **kwargs)
                            attn_out = attn_out.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate.reshape(*input_shape, -1))
                            return smod.o_proj(attn_out), attn_w
                    return ofwd(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
                return patched_fwd
            handles_13.append((sa, sa.forward))
            sa.forward = mk_fwd(sa, li, orig_fwd)
        try:
            with torch.no_grad():
                logits_13 = model(input_ids=inp_long, use_cache=False).logits[0, len(p_ids) - 1 : -1].float().cpu()
        finally:
            for sa, orig in handles_13:
                sa.forward = orig
        nkl = float((p_ref * (F.log_softmax(long_ref, dim=-1) - F.log_softmax(logits_13, dim=-1))).sum(dim=-1).mean().item())
        t1 = float((logits_13.argmax(dim=-1) == long_ref.argmax(dim=-1)).float().mean().item() * 100.0)
        mc = sum(mass_captures) / max(1, len(mass_captures))
        return {"softmax_mass_pct": round(mc * 100.0, 2), "long_needle_kl": round(nkl, 6), "top1_pct": round(t1, 2)}

    s13_512 = eval_s13(512)
    s13_768 = eval_s13(768)
    print(f"  [S13] 96d Prefix Cascade top-512: {s13_512} | top-768: {s13_768}", flush=True)
    return {
        "s11": {"mean_recall2048_pct": round(mean_rec, 2), "long_needle_kl": round(s11_nkl, 6), "top1_pct": round(s11_top1, 2)},
        "s12": s12_2b,
        "s13": {"top_512": s13_512, "top_768": s13_768},
    }


def _ple_ngram_indices(ngram_mod: Any, token_ids: list[int]) -> list[int]:
    dev = ngram_mod.layer_multipliers.device
    inp = torch.tensor([token_ids], dtype=torch.long, device=dev)
    shifted = [ngram_mod._shift_right_ignore_eos(inp, s) for s in range(ngram_mod.ngram_size)]
    blocks = []
    for ngram in range(2, ngram_mod.ngram_size + 1):
        start_idx = (ngram - 2) * ngram_mod.heads_per_ngram
        end_idx = start_idx + ngram_mod.heads_per_ngram
        mixed_ids = shifted[0] * ngram_mod.layer_multipliers[0]
        for position in range(1, ngram):
            mixed_ids = torch.bitwise_xor(mixed_ids, shifted[position] * ngram_mod.layer_multipliers[position])
        h_sizes = ngram_mod.ngram_heads_vocab_sizes[start_idx:end_idx]
        h_offs = ngram_mod.ngram_heads_offsets[start_idx:end_idx]
        ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), h_sizes.view(1, 1, -1)) + h_offs.view(1, 1, -1)
        blocks.append(ngram_ids)
    return torch.cat(blocks, dim=-1).reshape(-1).cpu().tolist()


def test_s17_ple_zipf(model: nn.Module, tok: Any) -> dict[str, Any]:
    print("\n--- [FR-B1-S17] 20.5B PLE Zipf Hot-Cache Hit Rate (Disjoint >=20K Calib -> Unseen Eval+Needle) ---", flush=True)
    lm = get_lm(model)
    ngram_mod = lm.layers[1].ple.ple_embedding

    # 1. Warm up Zipf frequency table from >=20K-token DISJOINT calibration corpus
    ids_cal = build_disjoint_calib_corpus(tok, min_tokens=20480)
    cal_flat_idx = _ple_ngram_indices(ngram_mod, ids_cal)
    counts = Counter(cal_flat_idx)

    # 2. Evaluate cache hit rate on unseen EVAL_ITEMS + long_needle
    long_needle = "\n".join(
        [f"Record {i:04d}: voltage=12.{i%9}V temp=4{i%8}C hash=0x{(i*7919)&0xFFFF:04X} status=OK." for i in range(1, 140)]
        + ["CRITICAL RECORD: The exact secret passkey is QWEN4-KEY-88412-ZULU."]
        + [f"Record {i:04d}: voltage=12.{i%9}V temp=4{i%8}C hash=0x{(i*7919)&0xFFFF:04X} status=OK." for i in range(140, 280)]
    ) + "\nQuestion: What is the exact secret passkey?\nAnswer: The exact secret passkey is QWEN4-KEY-88412-ZULU."
    eval_texts = [p + c for _, p, c in EVAL_ITEMS] + [long_needle]
    eval_flat_idx: list[int] = []
    eval_tok_cnt = 0
    for txt in eval_texts:
        e_ids = tok.encode(txt, add_special_tokens=True)
        eval_tok_cnt += len(e_ids)
        eval_flat_idx.extend(_ple_ngram_indices(ngram_mod, e_ids))

    total_q = len(eval_flat_idx)
    res: dict[str, Any] = {
        "calib_tokens": len(ids_cal),
        "calib_queries": len(cal_flat_idx),
        "calib_unique_rows": len(counts),
        "eval_tokens": eval_tok_cnt,
        "total_queries": total_q,
        "eval_unique_rows": len(set(eval_flat_idx)),
    }
    for cap_rows, label in [(16384, "2MB_16K"), (65536, "8MB_64K"), (262144, "32MB_256K"), (2097152, "256MB_2M"), (4194304, "512MB_4M")]:
        hot_cache = set(k for k, _ in counts.most_common(cap_rows))
        hits = sum(1 for x in eval_flat_idx if x in hot_cache)
        res[label] = round(hits / max(1, total_q) * 100.0, 2)
    print(f"  [S17-disjoint] cal_tok={len(ids_cal)} (uniq={len(counts)}), eval_q={total_q} (uniq={res['eval_unique_rows']}) | hit_rates={res}", flush=True)
    return res


def test_s18_s19_s25_moe_and_hc_fp8(model: nn.Module, tok: Any, ora: dict) -> dict[str, Any]:
    print("\n--- [FR-B1-S18, S19, S25] Early Gate Recall, 128-Block SiLU Silence, HC->FP8 Act Quant ---", flush=True)
    lm = get_lm(model)
    # S18: Compare pre-attn gate(attn_hc_combine(x)) top-2 vs actual post-attn gate(mlp_hc_combine(x)) top-8 across 40L
    early_hits_in_top8 = []
    early_hits_in_top2 = []
    handles = []
    for li, layer in enumerate(lm.layers):
        def mk_s18(lyr):
            def hk(mod, inp, out):
                # out of attn_hyper_connection is (mixed_input, hyper_input, injection_weights)
                early_logits = F.linear(out[0].reshape(-1, out[0].shape[-1]), lyr.mlp.gate.weight)
                early_top2 = early_logits.topk(2, dim=-1).indices
                lyr._s18_early = early_top2
            return hk
        def mk_s18_post(lyr):
            def hk(mod, inp, out):
                # out of mlp.gate is (router_logits, router_scores, router_indices)
                actual_top8 = out[2]
                early_top2 = lyr._s18_early
                match8 = (early_top2.unsqueeze(-1) == actual_top8.unsqueeze(-2)).any(dim=-1).float().mean().item()
                match2 = (early_top2.unsqueeze(-1) == actual_top8[:, :2].unsqueeze(-2)).any(dim=-1).float().mean().item()
                early_hits_in_top8.append(match8)
                early_hits_in_top2.append(match2)
            return hk
        handles.append(layer.attn_hyper_connection.register_forward_hook(mk_s18(layer)))
        handles.append(layer.mlp.gate.register_forward_hook(mk_s18_post(layer)))
    eval_prefill_metrics(model, tok, ora)
    for h in handles:
        h.remove()
    handles.clear()
    s18_r8 = sum(early_hits_in_top8) / max(1, len(early_hits_in_top8)) * 100.0
    s18_r2 = sum(early_hits_in_top2) / max(1, len(early_hits_in_top2)) * 100.0
    print(f"  [S18] Pre-GDN/QSA gate Top-2 recall in actual Top-8={s18_r8:.2f}% | in Top-2={s18_r2:.2f}%", flush=True)

    # S19: 128-block SiLU(gate)*up silence rate & KL sweep
    block_maxes = []
    for li, layer in enumerate(lm.layers):
        ex = layer.mlp.experts
        orig_apply = ex._apply_gate
        def mk_gate(orig):
            def patched(gu):
                act = orig(gu)  # [N_tok_exp, 512]
                if act.numel() > 0:
                    bmax = act.float().abs().view(-1, 4, 128).amax(dim=-1)
                    block_maxes.append(bmax.reshape(-1).detach().cpu())
                return act
            return patched
        ex._apply_gate = mk_gate(orig_apply)
        handles.append((ex, orig_apply))
    eval_prefill_metrics(model, tok, ora)
    for ex, orig in handles:
        ex._apply_gate = orig
    handles.clear()
    all_bmax = torch.cat(block_maxes, dim=0)
    q10, q25, q50 = [float(torch.quantile(all_bmax, q).item()) for q in (0.10, 0.25, 0.50)]
    print(f"  [S19] 128-block max(|SiLU*up|) quantiles: P10={q10:.4f}, P25={q25:.4f}, P50={q50:.4f}", flush=True)
    s19_res = {"p10": round(q10, 4), "p25": round(q25, 4), "p50": round(q50, 4)}
    for frac_label, tau in [("q15", float(torch.quantile(all_bmax, 0.15).item())), ("q25", q25), ("q40", float(torch.quantile(all_bmax, 0.40).item()))]:
        skip_cnt, tot_cnt = [0], [0]
        for li, layer in enumerate(lm.layers):
            ex = layer.mlp.experts
            orig_apply = ex._apply_gate
            def mk_skip(orig, t):
                def patched(gu):
                    act = orig(gu)
                    if act.numel() > 0:
                        b = act.view(-1, 4, 128)
                        mask = b.abs().amax(dim=-1, keepdim=True) >= t
                        skip_cnt[0] += int((~mask).sum().item())
                        tot_cnt[0] += int(mask.numel())
                        act = (b * mask.to(b.dtype)).view_as(act)
                    return act
                return patched
            ex._apply_gate = mk_skip(orig_apply, tau)
            handles.append((ex, orig_apply))
        m_19, _ = eval_prefill_metrics(model, tok, ora)
        for ex, orig in handles:
            ex._apply_gate = orig
        handles.clear()
        spct = skip_cnt[0] / max(1, tot_cnt[0]) * 100.0
        s19_res[frac_label] = {"tau": round(tau, 4), "skip_pct": round(spct, 2), **m_19}
        print(f"  [S19] {frac_label} (tau={tau:.4f}, skip={spct:.1f}%): {m_19}", flush=True)

    # S25 (Quality): Fused HC Combine + RMSNorm + Dynamic Block-128 FP8 Activation Quantizer
    handles_25 = []
    for li, layer in enumerate(lm.layers):
        for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
            def hk25(mod, inp, out):
                # out = (mixed_input, hyper_input, injection_weights)
                x = out[0].float()
                orig_shape = x.shape
                g = x.view(-1, 128)
                amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
                sc = 448.0 / amax
                qf = ((g * sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() / sc).view(orig_shape).to(out[0].dtype)
                return (qf, out[1], out[2])
            handles_25.append(hc.register_forward_hook(hk25))
    m_25, _ = eval_prefill_metrics(model, tok, ora)
    for h in handles_25:
        h.remove()
    print(f"  [S25] Dynamic Block-128 FP8 HC Output: {m_25}", flush=True)

    return {
        "s18": {"early_top2_in_actual_top8_pct": round(s18_r8, 2), "early_top2_in_actual_top2_pct": round(s18_r2, 2)},
        "s19": s19_res,
        "s25_quality": m_25,
    }


def test_s20_mtp_sam16_arbiter(model: nn.Module, tok: Any, model_path: str) -> dict[str, Any]:
    print("\n--- [FR-B1-S20] Native MTP + SAM16/DIFF-MIRROR Lossless Copy Arbiter ---", flush=True)
    # Check MTP acceptance & SAM16 suffix extension on agentic/code/refactor traces
    from safetensors import safe_open
    idx = json.loads((os.path.join(model_path, "model.safetensors.index.json")) if False else open(os.path.join(model_path, "model.safetensors.index.json")).read())
    mtp_keys = [k for k in idx["weight_map"] if k.startswith("mtp.")]
    # Evaluate real SAM16 suffix extension on code_lru / code_topo / refactor prompts using actual Qwen4 top-1 predictions
    dev = get_input_device(model)
    agentic_prompt = (
        "Refactor this Python class to add TTL support while keeping all existing methods intact:\n```python\n"
        + EVAL_ITEMS[2][2]
        + "\n```\nRefactored version:\n```python\n"
    )
    refactored_cont = (
        "from collections import OrderedDict\nimport time\nclass LRUCache:\n"
        "    def __init__(self, cap, ttl=60):\n"
        "        self.cap = cap\n        self.ttl = ttl\n        self.od = OrderedDict()\n"
        "    def get(self, k):\n"
        "        if k not in self.od: return -1\n"
        "        self.od.move_to_end(k)\n        return self.od[k]\n"
        "    def put(self, k, v):\n"
        "        self.od[k] = v\n        self.od.move_to_end(k)\n"
        "        if len(self.od) > self.cap: self.od.popitem(last=False)\n```"
    )
    p_ids = tok.encode(agentic_prompt, add_special_tokens=True)
    c_ids = tok.encode(refactored_cont, add_special_tokens=False)
    full_ids = p_ids + c_ids
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=dev), use_cache=False).logits[0].float()
    preds = logits[len(p_ids) - 1 : -1].argmax(dim=-1).tolist()

    # Exact SAM16 / context n-gram copy simulation:
    # 1. MTP-only (k=1 step w/ 89% acc, or k=2 w/ 89% + 68% = 1.57 expected bonus => 1 + 0.89 + 0.89*0.68 = 2.50? Or 1-step MTP = 1.89)
    # 2. Copy-first + MTP(t+1) + SAM16 suffix extension from t+1!
    hist = list(p_ids)
    i = 0
    rounds_mtp1 = 0
    rounds_arbiter = 0
    mtp_calls_mtp1 = 0
    mtp_calls_arbiter = 0
    accepted_arbiter = 0

    def sam_match(history: list[int], min_len: int = 3, max_ext: int = 8) -> list[int]:
        if len(history) < min_len:
            return []
        tail = tuple(history[-min_len:])
        # search latest occurrence in history[:-1]
        for pos in range(len(history) - min_len - 1, -1, -1):
            if tuple(history[pos : pos + min_len]) == tail:
                return history[pos + min_len : pos + min_len + max_ext]
        return []

    # Baseline: copy_first + 1-step MTP (model greedy match proxy for MTP step-1 ~89% accept)
    i = 0
    h1 = list(p_ids)
    acc_copy_mtp1 = 0
    while i < len(c_ids):
        rounds_mtp1 += 1
        draft = sam_match(h1, min_len=4, max_ext=8)
        if draft:
            acc = 0
            for d in draft:
                if i + acc < len(c_ids) and d == c_ids[i + acc]:
                    acc += 1
                else:
                    break
            step = acc + 1
            acc_copy_mtp1 += step
            h1.extend(c_ids[i : i + step])
            i += step
        else:
            mtp_calls_mtp1 += 1
            # 1-step MTP accepts if preds[i] == c_ids[i] (proxy or 89% nominal)
            step = 2 if (preds[i] == c_ids[i] and i + 1 < len(c_ids)) else 1
            acc_copy_mtp1 += step
            h1.extend(c_ids[i : i + step])
            i += step

    # Arbiter: copy_first(>=4) -> else 1-step MTP(t+1) -> SAM16 seeded with [hist, t+1]!
    i = 0
    h2 = list(p_ids)
    while i < len(c_ids):
        rounds_arbiter += 1
        draft = sam_match(h2, min_len=4, max_ext=8)
        if draft:
            acc = 0
            for d in draft:
                if i + acc < len(c_ids) and d == c_ids[i + acc]:
                    acc += 1
                else:
                    break
            step = acc + 1
            accepted_arbiter += step
            h2.extend(c_ids[i : i + step])
            i += step
        else:
            mtp_calls_arbiter += 1
            if preds[i] == c_ids[i] and i + 1 < len(c_ids):
                # Seed SAM16 with t+1 = c_ids[i]!
                ext = sam_match(h2 + [c_ids[i]], min_len=3, max_ext=8)
                acc_ext = 0
                for d in ext:
                    if i + 1 + acc_ext < len(c_ids) and d == c_ids[i + 1 + acc_ext]:
                        acc_ext += 1
                    else:
                        break
                step = 2 + acc_ext
            else:
                step = 1
            accepted_arbiter += step
            h2.extend(c_ids[i : i + step])
            i += step

    tok_per_rnd_base = len(c_ids) / max(1, rounds_mtp1)
    tok_per_rnd_arb = len(c_ids) / max(1, rounds_arbiter)
    delta = tok_per_rnd_arb - tok_per_rnd_base
    print(
        f"  [S20] mtp_keys={len(mtp_keys)} | base(copy+MTP1)={tok_per_rnd_base:.2f} tok/rnd | "
        f"arbiter(MTP1->SAM16)={tok_per_rnd_arb:.2f} tok/rnd (delta=+{delta:.2f}, mtp_calls={mtp_calls_arbiter})",
        flush=True,
    )
    return {
        "mtp_keys": len(mtp_keys),
        "n_cont_tokens": len(c_ids),
        "base_tok_per_round": round(tok_per_rnd_base, 3),
        "arbiter_tok_per_round": round(tok_per_rnd_arb, 3),
        "delta_tok_per_round": round(delta, 3),
        "mtp_calls_saved_vs_all_mtp": int(rounds_arbiter - mtp_calls_arbiter),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-tail", action="store_true", help="Run S17, S18, S19, S20, S25 only")
    ap.add_argument("--only-s17", action="store_true", help="Run S17 (disjoint PLE Zipf cache) only")
    args = ap.parse_args()

    t0 = time.time()
    tok, model = load_qwen4(args.model_path)
    if args.only_s17:
        results = {
            "S17": test_s17_ple_zipf(model, tok),
            "elapsed_s": round(time.time() - t0, 1),
        }
    else:
        m_ora, ora_logits = eval_prefill_metrics(model, tok, None)
        print(f"[Oracle] PPL={m_ora['ppl']:.5f}", flush=True)

        results = {"oracle": m_ora}
        if not args.only_tail:
            results["S02"] = test_s02_hc_stream_folding(model, tok, ora_logits)
            results["S03"] = test_s03_hc_wdown_svd(model, tok, ora_logits)
            results["S04"] = test_s04_safe_topk_head(model, tok)
            results["S06_S08"] = test_s06_s08_gdn_spectrum_and_replay(model, tok)
            results["S11_S12_S13"] = test_s11_s12_s13_qsa(model, tok, ora_logits)
        results["S17"] = test_s17_ple_zipf(model, tok)
        results["S18_S19_S25"] = test_s18_s19_s25_moe_and_hc_fp8(model, tok, ora_logits)
        results["S20"] = test_s20_mtp_sam16_arbiter(model, tok, args.model_path)
        results["elapsed_s"] = round(time.time() - t0, 1)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved {args.out} in {results['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
