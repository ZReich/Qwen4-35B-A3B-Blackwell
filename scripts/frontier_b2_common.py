#!/usr/bin/env python3
"""
Shared Stage-2/Stage-3 Upgraded Anti-Drift Evaluation Harness for Batch 2
(FR-B2-01..FR-B2-50 + Stage-3 Zombie Synergies) on Qwen/Qwen4-35B-A3B-FP8.

Measures:
  - Hardware/engine noise floor eta_0 (B=1 vs B=8 and kernel mode toggle)
  - 40-chunk x 512-token multi-domain KLD, KLD_net = KLD - eta_0, Same-Top-Token %,
    and thin-margin (m_t < 0.5 nats) Same-Top-Token %
  - 120-item paired McNemar suite (30 code, 30 JSON tool-call, 30 math, 30 fork/needle)
    recording token-level & item-level (n_10, n_01, n_cc, n_ww, exact_p)
  - Per-layer MoE Top-8 Router Jaccard across all 40 layers (256+ pinned tokens)
  - GDN recurrent state rel-RMS at 512 and 32k rollout
  - QSA 512-block Indexer overlap across all 10 QSA layers (3072-token context)
  - Mia's proxy_err / out_S for converter methods
  - NVML GPU power (W <= 300.00 W) and VRAM GiB
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

FORBIDDEN_EVAL_SUBSTRINGS = (
    "7^2026",
    "2401 == 1",
    "x^2 + y^2 = 58",
    "LRUCache",
    "OrderedDict",
    "lex_topo",
    "QWEN4-KEY-88412-ZULU",
    "Telemetry #",
    "CRITICAL RECORD:",
    "B2-MC-ITEM-",
)


def query_gpu_telemetry(gpu_idx: int = 1) -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_idx}",
                "--query-gpu=power.draw,power.limit,memory.used,clocks.sm,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_idx": gpu_idx,
            "power_w": float(parts[0]),
            "power_limit_w": float(parts[1]),
            "vram_used_mib": float(parts[2]),
            "sm_mhz": int(float(parts[3])),
            "temp_c": int(float(parts[4])),
        }
    except Exception as exc:
        return {"gpu_idx": gpu_idx, "error": str(exc)}


def build_120_mcnemar_items() -> list[tuple[str, str, str, str]]:
    """Deterministic 120-item paired McNemar suite (30 code, 30 json, 30 math, 30 fork/needle)."""
    items: list[tuple[str, str, str, str]] = []

    # 30 Coding items (Python / Rust / SQL / TypeScript / Go)
    for i in range(30):
        k = (i * 7 + 3) % 29 + 2
        if i % 3 == 0:
            p = (
                f"Write a Python function `ring_step_{i}(buf, head, cap)` that advances "
                f"a ring buffer index by {k} modulo cap:\n```python\n"
            )
            c = f"def ring_step_{i}(buf, head, cap):\n    nxt = (head + {k}) % cap\n    return buf[nxt], nxt\n```"
        elif i % 3 == 1:
            p = f"Write a SQL query selecting the top {k} active services by latency_ms from table `svc_metrics_{i}`:\n```sql\n"
            c = f"SELECT service_id, latency_ms FROM svc_metrics_{i} WHERE active = TRUE ORDER BY latency_ms ASC LIMIT {k};\n```"
        else:
            p = f"Implement a TypeScript helper `clampRange_{i}(val, lo, hi)` clamping to [{k}, {k+50}]:\n```ts\n"
            c = f"export function clampRange_{i}(val: number, lo = {k}, hi = {k+50}): number {{\n  return Math.min(hi, Math.max(lo, val));\n}}\n```"
        items.append((f"code_{i:02d}", "code", p, c))

    # 30 JSON tool-call items
    tools = ["read_file", "search_index", "apply_patch", "run_tests", "fetch_metrics", "query_state"]
    for i in range(30):
        t = tools[i % len(tools)]
        port = 7100 + i
        p = (
            f"Emit a single strict JSON tool call for `{t}` on target `node-{i:02d}` "
            f"port {port} with dry_run={str(i % 2 == 0).lower()}:\n"
        )
        c = f'{{"tool": "{t}", "arguments": {{"host": "node-{i:02d}", "port": {port}, "dry_run": {str(i % 2 == 0).lower()}}}}}'
        items.append((f"json_{i:02d}", "json_tool", p, c))

    # 30 Math items (modular arithmetic, linear systems, combinatorics)
    for i in range(30):
        if i % 3 == 0:
            a = 3 + (i % 7)
            b = 5 + (i % 5)
            p = f"Problem: Compute ({a} * {b} + {i}) mod 17.\nSolution:"
            ans = (a * b + i) % 17
            c = f" Since {a} * {b} + {i} = {a*b+i}, reducing modulo 17 gives {ans}."
        elif i % 3 == 1:
            x0 = 4 + (i % 9)
            y0 = 2 + (i % 6)
            p = f"Problem: If x + y = {x0 + y0} and x - y = {x0 - y0}, find x * y.\nSolution:"
            c = f" Adding the equations yields 2x = {2*x0}, so x = {x0} and y = {y0}, giving x * y = {x0 * y0}."
        else:
            n = 5 + (i % 6)
            p = f"Problem: How many 2-element subsets does a set of {n} items have?\nSolution:"
            c = f" The binomial coefficient C({n}, 2) equals {n} * {n-1} / 2 = {n*(n-1)//2}."
        items.append((f"math_{i:02d}", "math", p, c))

    # 30 Near-tie / Fork / Needle items
    for i in range(30):
        if i < 15:
            tag = f"XK-{1000 + i * 37}"
            lines = [f"Log {j:03d}: volt=11.{j%9}V crc=0x{(j*4099)&0xFFFF:04X}." for j in range(1, 20)]
            lines.append(f"AUDIT TAG: The archived passkey is {tag}.")
            lines.extend(f"Log {j:03d}: volt=11.{j%9}V crc=0x{(j*4099)&0xFFFF:04X}." for j in range(20, 40))
            p = "\n".join(lines) + "\nQuestion: State the archived passkey.\nAnswer:"
            c = f" The archived passkey is {tag}."
        else:
            val = 12 + i
            p = (
                f"Choose strictly between Option A (threshold={val}) and Option B (threshold={val+1}): "
                f"since latency={val}ms meets <= {val}ms, select Option"
            )
            c = f" A because {val} <= {val} satisfies the bound."
        items.append((f"fork_{i:02d}", "fork_needle", p, c))

    assert len(items) == 120
    return items


def build_disjoint_eval_and_cal(
    tok: Any,
    cal_data_dir: str,
    n_cal_seqs: int = 48,
    cal_seq_len: int = 512,
) -> dict[str, Any]:
    """Build strictly disjoint 40x512 eval chunks, 120 McNemar items, and multi-domain cal_ids."""
    cal_dir = Path(cal_data_dir)
    domains = ["code.utf8", "c4.utf8", "wiki.utf8", "technical.utf8"]
    held_chunks: list[Any] = []
    cal_heads: dict[str, list[int]] = {}
    cal_chunks: list[Any] = []

    def _to_arr(seq: list[int]) -> Any:
        return torch.tensor(seq, dtype=torch.long) if torch is not None else np.array(seq, dtype=np.int64)

    def _stack(items: list[Any]) -> Any:
        return torch.stack(items, dim=0) if torch is not None else np.stack(items, axis=0)

    for fn in domains:
        txt = (cal_dir / fn).read_text(encoding="utf-8", errors="ignore")
        ids = tok.encode(txt, add_special_tokens=False)
        # Last 10,240 tokens strictly reserved for held-out eval (10 chunks x 512 tokens)
        held_tail = ids[-10240:]
        cal_heads[fn] = ids[:-16384]  # 6k-token safety buffer between cal and held-out
        for c_i in range(10):
            s = c_i * 512
            if s + 512 <= len(held_tail):
                held_chunks.append(_to_arr(held_tail[s : s + 512]))

    assert len(held_chunks) == 40, f"Expected 40 held chunks, got {len(held_chunks)}"
    eval_40 = _stack(held_chunks)  # [40, 512]
    mcnemar_items = build_120_mcnemar_items()

    # Build 13-gram index from eval_40 + tokenized mcnemar_items to purge boilerplate overlaps
    eval_13grams: set[tuple[int, ...]] = set()
    for r in range(eval_40.shape[0]):
        row_l = eval_40[r].tolist()
        for idx in range(len(row_l) - 12):
            eval_13grams.add(tuple(row_l[idx : idx + 13]))
    for _, _, prompt, cont in mcnemar_items:
        mc_l = tok.encode(prompt + cont, add_special_tokens=False)
        for idx in range(max(0, len(mc_l) - 12)):
            eval_13grams.add(tuple(mc_l[idx : idx + 13]))

    def _has_13gram_overlap(seq_l: list[int]) -> bool:
        for idx in range(max(0, len(seq_l) - 12)):
            if tuple(seq_l[idx : idx + 13]) in eval_13grams:
                return True
        return False

    per_dom = n_cal_seqs // 4
    for fn in domains:
        cal_head = cal_heads[fn]
        max_start = len(cal_head) - cal_seq_len
        stride = max(cal_seq_len, max_start // max(1, per_dom))
        used_starts: set[int] = set()
        for r in range(per_dom):
            s = min(r * stride, max_start)
            found = False
            while s <= max_start:
                cand = cal_head[s : s + cal_seq_len]
                if s not in used_starts and not _has_13gram_overlap(cand):
                    cal_chunks.append(_to_arr(cand))
                    used_starts.add(s)
                    found = True
                    break
                s += 128
            if not found:
                # Wrap scan from 0 in steps of 128 if tail scan exhausted
                for s_w in range(0, max_start + 1, 128):
                    cand = cal_head[s_w : s_w + cal_seq_len]
                    if s_w not in used_starts and not _has_13gram_overlap(cand):
                        cal_chunks.append(_to_arr(cand))
                        used_starts.add(s_w)
                        found = True
                        break
            assert found, f"Could not find 0-overlap 13-gram cal chunk for {fn} slot {r}"

    cal_ids = _stack(cal_chunks)    # [48, 512]

    # Add synthetic BFCL/tool-call calibration traces strictly disjoint from McNemar items
    gap4_texts = []
    verbs = ["allocate", "normalize", "reconcile", "partition", "stabilize", "schedule", "inspect", "compress"]
    nouns = ["tensor", "buffer", "stream", "channel", "bucket", "segment", "window", "lattice"]
    for step in range(256):
        v = verbs[(step * 3) % len(verbs)]
        n = nouns[(step * 5 + 1) % len(nouns)]
        gap4_texts.append(
            f'{{"fn": "sys_{v}_{n}", "args": {{"depth": {16 + step % 64}, "ratio": {round(0.1 + (step % 9) * 0.1, 2)}}}}}\n'
            f"def handle_{v}_{step % 17}(arr, limit={8 + step % 15}):\n"
            f"    return [x for x in arr if x < limit]\n"
        )
    gap4_str = "\n".join(gap4_texts)
    for bad in FORBIDDEN_EVAL_SUBSTRINGS:
        assert bad not in gap4_str, f"Leak in gap4_str: {bad}"
    gap4_ids = tok.encode(gap4_str, add_special_tokens=False)
    gap4_rows = []
    max_g_start = max(0, len(gap4_ids) - 512)
    for r in range(16):
        s = (r * 512) % max(1, max_g_start)
        while s <= max_g_start and _has_13gram_overlap(gap4_ids[s : s + 512]):
            s += 128
        assert s <= max_g_start, f"Gap-4 overlap unresolvable at row {r}"
        gap4_rows.append(_to_arr(gap4_ids[s : s + 512]))
    cal_gap4 = _stack(gap4_rows)

    # Assert strict 0 13-gram overlap across cal_ids and cal_gap4 vs eval_40 & mcnemar_items
    for row in cal_ids.tolist():
        assert not _has_13gram_overlap(row), "13-gram overlap detected in cal_ids"
    for row in cal_gap4.tolist():
        assert not _has_13gram_overlap(row), "13-gram overlap detected in cal_gap4"

    # 3072-token held-out sequence for QSA indexer 512-block capture (> 2048 budget)
    long_3k = eval_40[:6].reshape(1, -1).clone() if torch is not None else eval_40[:6].reshape(1, -1).copy()  # [1, 3072]

    return {
        "eval_40": eval_40,
        "cal_ids": cal_ids,
        "cal_gap4": cal_gap4,
        "long_3k": long_3k,
        "mcnemar_items": mcnemar_items,
    }


def _exact_mcnemar_p(n_10: int, n_01: int) -> float:
    n = n_10 + n_01
    if n == 0:
        return 1.0
    k = min(n_10, n_01)
    tot = 0.0
    for i in range(0, k + 1):
        tot += math.comb(n, i) * (0.5 ** n)
    return min(1.0, round(2.0 * tot, 6))


def capture_router_and_qsa_exl3(model: Any, eval_40: torch.Tensor, long_3k: torch.Tensor) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Capture 40-layer router logits on 256 pinned tokens and 10-layer QSA top-512 blocks on 3072 tokens."""
    captured_r: dict[int, list[torch.Tensor]] = {}
    captured_qsa: dict[int, torch.Tensor] = {}
    origs: list[tuple[Any, str, Any]] = []

    for mod in model.modules:
        if hasattr(mod, "mlp") and hasattr(mod.mlp, "routing_fn"):
            mlp = mod.mlp
            li = mod.layer_idx
            orig_fn = mlp.routing_fn
            origs.append((mlp, "routing_fn", orig_fn))

            def _mk_r(layer_i: int, fn: Any):
                def _hook(bsz: int, rcfg: Any, z: Any, params: dict):
                    sel, rw = fn(bsz, rcfg, z, params)
                    gt = rcfg.gate_tensor.float()
                    logits = (z.float() @ gt) if gt.shape[0] == z.shape[-1] else (z.float() @ gt.T)
                    captured_r.setdefault(layer_i, []).append(logits.detach().cpu())
                    return sel, rw
                return _hook

            mlp.routing_fn = _mk_r(li, orig_fn)

        idxr = getattr(getattr(mod, "attn", None), "qsa_indexer", None)
        if idxr is not None:
            li = mod.layer_idx
            orig_sa = idxr.sparse_attend_nc
            origs.append((idxr, "sparse_attend_nc", orig_sa))

            def _mk_qsa(layer_i: int, id_mod: Any, fn: Any):
                def _hook_sa(attn: Any, q: Any, k: Any, v: Any, q_idx: Any, pooled: Any):
                    seq = q.shape[1]
                    thresh = id_mod.sparse_threshold()
                    if seq > thresh and layer_i not in captured_qsa:
                        scores = id_mod.block_scores(q_idx[:, thresh:], pooled)
                        nb = pooled.shape[1]
                        abs_pos = torch.arange(thresh, seq, device=scores.device)
                        nb_q = (abs_pos + 1) // id_mod.compress_ratio
                        block_j = torch.arange(nb, device=scores.device)
                        scores = scores.masked_fill(block_j.unsqueeze(0) >= nb_q.unsqueeze(1), -torch.inf)
                        kk = min(id_mod.block_topk, nb)
                        captured_qsa[layer_i] = scores.topk(kk, dim=-1).indices[0].detach().cpu()
                    return fn(attn, q, k, v, q_idx, pooled)
                return _hook_sa

            idxr.sparse_attend_nc = _mk_qsa(li, idxr, orig_sa)

    try:
        with torch.no_grad():
            model.forward(eval_40[:1, :256])
            model.forward(long_3k)
    finally:
        for obj, attr, fn in origs:
            setattr(obj, attr, fn)

    return {li: torch.cat(vs, dim=0) for li, vs in captured_r.items()}, captured_qsa


def compare_router_and_qsa(
    ref_cap: tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]],
    cand_cap: tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]],
    dev: torch.device,
) -> dict[str, Any]:
    ref_r, ref_qsa = ref_cap
    cand_r, cand_qsa = cand_cap
    kls, jaccards = [], []
    flagged = []
    l39_jac = None
    for li in sorted(ref_r):
        if li not in cand_r:
            continue
        p = F.softmax(ref_r[li].to(dev), dim=-1)
        q_log = F.log_softmax(cand_r[li].to(dev), dim=-1)
        p_log = F.log_softmax(ref_r[li].to(dev), dim=-1)
        kls.append(float((p * (p_log - q_log)).sum(dim=-1).mean().item()))
        top_ref = ref_r[li].topk(8, dim=-1).indices
        top_cand = cand_r[li].topk(8, dim=-1).indices
        inter = (top_ref.unsqueeze(-1) == top_cand.unsqueeze(-2)).any(dim=-1).float().sum(dim=-1)
        jac = float((inter / (16.0 - inter)).mean().item())
        jaccards.append(jac)
        if li == 39:
            l39_jac = round(jac, 4)
        if jac < 0.95:
            flagged.append({"layer": li, "jaccard": round(jac, 4)})

    qsa_jaccards = {}
    for li in sorted(ref_qsa):
        if li in cand_qsa:
            a, b = ref_qsa[li].to(dev), cand_qsa[li].to(dev)
            inter = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(dim=-1).float().sum(dim=-1)
            kk = float(a.shape[-1])
            qsa_jaccards[li] = round(float((inter / (2.0 * kk - inter)).mean().item()), 4)

    return {
        "mean_router_kl": round(sum(kls) / max(1, len(kls)), 6),
        "mean_top8_jaccard": round(sum(jaccards) / max(1, len(jaccards)), 4),
        "min_top8_jaccard": round(min(jaccards) if jaccards else 0.0, 4),
        "l39_top8_jaccard": l39_jac,
        "flagged_lt_095_count": len(flagged),
        "qsa_mean_512block_jaccard": round(sum(qsa_jaccards.values()) / max(1, len(qsa_jaccards)), 4) if qsa_jaccards else None,
    }


def eval_anti_drift_suite(
    model: Any,
    tok: Any,
    suite: dict[str, Any],
    dev: torch.device,
    oracle: dict[str, Any] | None = None,
    eta_0: float = 0.0,
    batch_size_40: int = 8,
    include_router_qsa: bool = True,
) -> dict[str, Any]:
    """Run full 40-chunk KLD + 120-item McNemar + optional 40L router & 10L QSA indexer check."""
    eval_40 = suite["eval_40"]
    mcnemar_items = suite["mcnemar_items"]

    # 1. 40-chunk x 512-token KLD & thin-margin STT%
    nll_40, cnt_40 = 0.0, 0
    kl_40_sum, stt_40_ok, cnt_kl_40 = 0.0, 0, 0
    thin_ok, thin_cnt = 0, 0
    out_40: list[torch.Tensor] = []

    with torch.no_grad():
        for i0 in range(0, eval_40.shape[0], batch_size_40):
            batch = eval_40[i0 : i0 + batch_size_40]
            logits = model.forward(batch).float()  # [B, 512, V]
            for j in range(batch.shape[0]):
                idx = i0 + j
                pred = logits[j, :-1].to(dev)
                tgt = batch[j, 1:].to(dev)
                nll_40 += float(F.cross_entropy(pred, tgt, reduction="sum").item())
                cnt_40 += int(tgt.numel())
                if oracle is None:
                    out_40.append(pred.half().cpu())
                else:
                    ref = oracle["logits_40"][idx].to(dev).float()
                    p_ref = F.softmax(ref, dim=-1)
                    kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                    kl_40_sum += float(kl.sum().item())
                    ref_top = ref.argmax(dim=-1)
                    pred_top = pred.argmax(dim=-1)
                    eq = (pred_top == ref_top)
                    stt_40_ok += int(eq.sum().item())
                    cnt_kl_40 += int(kl.numel())
                    top2_v = ref.topk(2, dim=-1).values
                    thin_m = (top2_v[:, 0] - top2_v[:, 1]) < 0.5
                    if thin_m.any():
                        thin_ok += int(eq[thin_m].sum().item())
                        thin_cnt += int(thin_m.sum().item())

    # 2. 120-item paired McNemar suite (batched or sequential B=1)
    nll_mc, cnt_mc = 0.0, 0
    kl_mc_sum, stt_mc_ok, cnt_kl_mc = 0.0, 0, 0
    tok_n10, tok_n01, tok_cc, tok_ww = 0, 0, 0, 0
    item_n10, item_n01, item_cc, item_ww = 0, 0, 0, 0
    needle_kl_sum, needle_cnt = 0.0, 0
    out_mc: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for name, dom, prompt, cont in mcnemar_items:
            p_ids = tok.encode(prompt, add_special_tokens=False)
            c_ids = tok.encode(cont, add_special_tokens=False)
            inp = torch.tensor([p_ids + c_ids], dtype=torch.long)
            logits = model.forward(inp)[0].float()
            pred = logits[len(p_ids) - 1 : -1].to(dev)
            tgt = torch.tensor(c_ids, dtype=torch.long, device=dev)
            nll_mc += float(F.cross_entropy(pred, tgt, reduction="sum").item())
            cnt_mc += len(c_ids)
            if oracle is None:
                out_mc[name] = pred.half().cpu()
            else:
                ref = oracle["logits_mc"][name].to(dev).float()
                p_ref = F.softmax(ref, dim=-1)
                kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                kl_mc_sum += float(kl.sum().item())
                cnt_kl_mc += int(kl.numel())
                if dom == "fork_needle" and name.startswith("fork_0") or (dom == "fork_needle" and int(name.split("_")[1]) < 15):
                    needle_kl_sum += float(kl.sum().item())
                    needle_cnt += int(kl.numel())
                ref_top = ref.argmax(dim=-1)
                pred_top = pred.argmax(dim=-1)
                stt_mc_ok += int((pred_top == ref_top).sum().item())

                ref_ok_t = (ref_top == tgt)
                pred_ok_t = (pred_top == tgt)
                tok_n10 += int((ref_ok_t & ~pred_ok_t).sum().item())
                tok_n01 += int((~ref_ok_t & pred_ok_t).sum().item())
                tok_cc += int((ref_ok_t & pred_ok_t).sum().item())
                tok_ww += int((~ref_ok_t & ~pred_ok_t).sum().item())

                ref_item_ok = bool(ref_ok_t.all().item())
                pred_item_ok = bool(pred_ok_t.all().item())
                if ref_item_ok and not pred_item_ok:
                    item_n10 += 1
                elif not ref_item_ok and pred_item_ok:
                    item_n01 += 1
                elif ref_item_ok and pred_item_ok:
                    item_cc += 1
                else:
                    item_ww += 1

    router_qsa = {}
    cap = None
    if include_router_qsa:
        cap = capture_router_and_qsa_exl3(model, suite["eval_40"], suite["long_3k"])
        if oracle is not None and oracle.get("router_qsa_cap") is not None:
            router_qsa = compare_router_and_qsa(oracle["router_qsa_cap"], cap, dev)

    kld_40 = round(kl_40_sum / max(1, cnt_kl_40), 6) if oracle is not None else 0.0
    kld_mc = round(kl_mc_sum / max(1, cnt_kl_mc), 6) if oracle is not None else 0.0
    needle_kl = round(needle_kl_sum / max(1, needle_cnt), 6) if oracle is not None else 0.0

    metrics = {
        "ppl_40chunk": round(math.exp(nll_40 / max(1, cnt_40)), 5),
        "kld_40chunk": kld_40,
        "eta_0": round(eta_0, 6),
        "kld_net": round(kld_40 - eta_0, 6) if oracle is not None else 0.0,
        "stt_40chunk_pct": round(stt_40_ok / max(1, cnt_kl_40) * 100.0, 3) if oracle is not None else 100.0,
        "thin_margin_stt_pct": round(thin_ok / max(1, thin_cnt) * 100.0, 3) if oracle is not None else 100.0,
        "ppl_120mc": round(math.exp(nll_mc / max(1, cnt_mc)), 5),
        "kld_120mc": kld_mc,
        "kld_net_120mc": round(kld_mc - eta_0, 6) if oracle is not None else 0.0,
        "stt_120mc_pct": round(stt_mc_ok / max(1, cnt_kl_mc) * 100.0, 3) if oracle is not None else 100.0,
        "needle_kl": needle_kl,
        "mcnemar_tok": {
            "n_10": tok_n10,
            "n_01": tok_n01,
            "n_cc": tok_cc,
            "n_ww": tok_ww,
            "total": cnt_kl_mc,
            "exact_p": _exact_mcnemar_p(tok_n10, tok_n01),
        },
        "mcnemar_item_120": {
            "n_10": item_n10,
            "n_01": item_n01,
            "n_cc": item_cc,
            "n_ww": item_ww,
            "total": len(mcnemar_items),
            "exact_p": _exact_mcnemar_p(item_n10, item_n01),
        },
        "router_qsa": router_qsa,
    }

    if oracle is None:
        return {
            "metrics": metrics,
            "logits_40": out_40,
            "logits_mc": out_mc,
            "router_qsa_cap": cap,
        }
    return metrics
