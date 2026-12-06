#!/usr/bin/env python3
"""Evaluation and hardware noise-floor measurement for Qwen4-35B-A3B EXL3 & UFR sweeps."""
from __future__ import annotations

import math
from typing import Any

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
        "from collections import OrderedDict\nclass LRUCache:\n    def __init__(self, cap):\n"
        "        self.cap = cap\n        self.od = OrderedDict()\n    def get(self, k):\n"
        "        if k not in self.od: return -1\n        self.od.move_to_end(k)\n        return self.od[k]\n"
        "    def put(self, k, v):\n        self.od[k] = v\n        self.od.move_to_end(k)\n"
        "        if len(self.od) > self.cap: self.od.popitem(last=False)\n```",
    ),
    (
        "code_topo",
        "Write Kahn's topological sort with a min-heap in Python:\n```python\n",
        "import heapq\ndef lex_topo(n, edges):\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n"
        "    for u, v in set(edges):\n        adj[u].append(v); indeg[v] += 1\n"
        "    h = [i for i in range(n) if indeg[i] == 0]\n    heapq.heapify(h)\n    out = []\n"
        "    while h:\n        u = heapq.heappop(h); out.append(u)\n        for v in adj[u]:\n"
        "            indeg[v] -= 1\n            if indeg[v] == 0: heapq.heappush(h, v)\n"
        "    return out if len(out) == n else []\n```",
    ),
    (
        "needle_1k",
        "\n".join(
            [f"Telemetry #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(1, 35)]
            + ["CRITICAL RECORD: The exact secret passkey is QWEN4-KEY-88412-ZULU. Quote verbatim."]
            + [f"Telemetry #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(35, 70)]
        )
        + "\nQuestion: What is the exact secret passkey?\nAnswer:",
        " The exact secret passkey is QWEN4-KEY-88412-ZULU.",
    ),
]


def eval_exllamav3_metrics(
    model: Any,
    tok: Any,
    heldout_ids: Any = None,
    oracle_eval: dict[str, Any] | None = None,
    oracle_held: list[Any] | None = None,
    dev: Any = None,
    kld_noise: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any], list[Any]]:
    """Evaluate PPL, KLD, KLD_net, Same-Top-Token %, NeedleKL, and per-item flips."""
    import torch
    import torch.nn.functional as F

    if dev is None:
        dev = torch.device("cuda:0")
    out_eval: dict[str, torch.Tensor] = {}
    out_held: list[torch.Tensor] = []
    nll_sum, tok_cnt = 0.0, 0
    kl_sum, top1_ok, kl_cnt = 0.0, 0, 0
    tok_worse, tok_better, tok_cc, tok_ww = 0, 0, 0, 0
    items_worse, items_better = 0, 0
    per_item: dict[str, Any] = {}
    needle_kl = 0.0

    with torch.no_grad():
        for name, prompt, cont in EVAL_ITEMS:
            p_ids = tok.encode(prompt, add_special_tokens=False)
            c_ids = tok.encode(cont, add_special_tokens=False)
            inp = torch.tensor([p_ids + c_ids], dtype=torch.long)
            logits = model.forward(inp)[0].float()
            pred = logits[len(p_ids) - 1 : -1].to(dev)
            tgt = torch.tensor(c_ids, dtype=torch.long, device=dev)
            item_nll = float(F.cross_entropy(pred, tgt, reduction="sum").item())
            item_ppl = round(math.exp(item_nll / max(1, len(c_ids))), 5)
            nll_sum += item_nll
            tok_cnt += len(c_ids)
            if oracle_eval is None:
                out_eval[name] = pred.cpu()
                per_item[name] = {"ppl": item_ppl, "nll": round(item_nll, 4), "tokens": len(c_ids)}
            else:
                ref = oracle_eval[name].to(dev)
                ora_nll = float(F.cross_entropy(ref, tgt, reduction="sum").item())
                ora_ppl = round(math.exp(ora_nll / max(1, len(c_ids))), 5)
                p_ref = F.softmax(ref, dim=-1)
                kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                item_kl = float(kl.mean().item())
                ref_top = ref.argmax(dim=-1)
                pred_top = pred.argmax(dim=-1)
                same_top = int((pred_top == ref_top).sum().item())
                fw = int(((ref_top == tgt) & (pred_top != tgt)).sum().item())
                fb = int(((ref_top != tgt) & (pred_top == tgt)).sum().item())
                fcc = int(((ref_top == tgt) & (pred_top == tgt)).sum().item())
                fww = int(((ref_top != tgt) & (pred_top != tgt)).sum().item())
                kl_sum += float(kl.sum().item())
                top1_ok += same_top
                kl_cnt += int(kl.numel())
                tok_worse += fw
                tok_better += fb
                tok_cc += fcc
                tok_ww += fww
                if item_nll > ora_nll + 1e-4:
                    items_worse += 1
                elif item_nll < ora_nll - 1e-4:
                    items_better += 1
                if name == "needle_1k":
                    needle_kl = item_kl
                per_item[name] = {
                    "ppl": item_ppl,
                    "oracle_ppl": ora_ppl,
                    "nll_delta": round(item_nll - ora_nll, 4),
                    "kl": round(item_kl, 6),
                    "kld_net": round(item_kl - kld_noise, 6),
                    "same_top_token_pct": round(same_top / max(1, len(c_ids)) * 100.0, 2),
                    "flipped_worse": fw,
                    "flipped_better": fb,
                    "both_right": fcc,
                    "both_wrong": fww,
                }

        held_nll, held_cnt = 0.0, 0
        held_kl_sum, held_top1, held_kl_cnt = 0.0, 0, 0
        held_fw, held_fb, held_cc, held_ww = 0, 0, 0, 0
        if heldout_ids is not None:
            for r in range(heldout_ids.shape[0]):
                inp = heldout_ids[r : r + 1]
                logits = model.forward(inp)[0].float()
                pred = logits[:-1].to(dev)
                tgt = inp[0, 1:].to(dev)
                held_nll += float(F.cross_entropy(pred, tgt, reduction="sum").item())
                held_cnt += int(tgt.numel())
                if oracle_held is None:
                    out_held.append(pred.cpu())
                else:
                    ref = oracle_held[r].to(dev)
                    p_ref = F.softmax(ref, dim=-1)
                    kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                    ref_top, pred_top = ref.argmax(dim=-1), pred.argmax(dim=-1)
                    held_kl_sum += float(kl.sum().item())
                    held_top1 += int((pred_top == ref_top).sum().item())
                    held_kl_cnt += int(kl.numel())
                    held_fw += int(((ref_top == tgt) & (pred_top != tgt)).sum().item())
                    held_fb += int(((ref_top != tgt) & (pred_top == tgt)).sum().item())
                    held_cc += int(((ref_top == tgt) & (pred_top == tgt)).sum().item())
                    held_ww += int(((ref_top != tgt) & (pred_top != tgt)).sum().item())

    raw_kl = round(kl_sum / max(1, kl_cnt), 6) if oracle_eval is not None else 0.0
    held_kl = round(held_kl_sum / max(1, held_kl_cnt), 6) if oracle_held else 0.0
    same_pct = round(top1_ok / max(1, kl_cnt) * 100.0, 2) if oracle_eval is not None else 100.0
    held_same_pct = round(held_top1 / max(1, held_kl_cnt) * 100.0, 2) if oracle_held else 100.0
    metrics = {
        "eval_ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
        "eval_kl": raw_kl,
        "kld_noise": round(kld_noise, 6),
        "kld_net": round(raw_kl - kld_noise, 6) if oracle_eval is not None else 0.0,
        "eval_top1_pct": same_pct,
        "same_top_token_pct": same_pct,
        "needle_kl": round(needle_kl, 6),
        "flipped_worse": tok_worse,
        "flipped_better": tok_better,
        "mcnemar_eval": {
            "n_10_degraded": tok_worse,
            "n_01_improved": tok_better,
            "n_cc_both_right": tok_cc,
            "n_ww_both_wrong": tok_ww,
            "total_tokens": kl_cnt,
        },
        "items_worse": items_worse,
        "items_better": items_better,
        "held_ppl": round(math.exp(held_nll / max(1, held_cnt)), 5) if held_cnt else 0.0,
        "held_kl": held_kl,
        "held_kld_net": round(held_kl - kld_noise, 6) if oracle_held else 0.0,
        "held_top1_pct": held_same_pct,
        "held_flipped_worse": held_fw,
        "held_flipped_better": held_fb,
        "mcnemar_held": {
            "n_10_degraded": held_fw,
            "n_01_improved": held_fb,
            "n_cc_both_right": held_cc,
            "n_ww_both_wrong": held_ww,
            "total_tokens": held_kl_cnt,
        },
        "per_item": per_item,
    }
    return metrics, out_eval, out_held


def measure_hardware_noise_floor(
    model: Any,
    tok: Any,
    heldout_ids: Any,
    oracle_eval: dict[str, Any],
    oracle_held: list[Any],
    dev: Any = None,
) -> dict[str, Any]:
    """Measure FP8 reference hardware noise floor (B=1 vs B=4 right-padded batch kernel variance)."""
    import torch
    import torch.nn.functional as F

    if dev is None:
        dev = torch.device("cuda:0")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    seqs, lens, p_lens, names = [], [], [], []
    for name, prompt, cont in EVAL_ITEMS[:4]:
        p_ids = tok.encode(prompt, add_special_tokens=False)
        c_ids = tok.encode(cont, add_special_tokens=False)
        s = p_ids + c_ids
        seqs.append(s)
        lens.append(len(s))
        p_lens.append(len(p_ids))
        names.append(name)
    max_l = max(lens)
    batch = torch.full((4, max_l), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        batch[i, : len(s)] = torch.tensor(s, dtype=torch.long)

    kl_sum, top1_ok, kl_cnt = 0.0, 0, 0
    with torch.no_grad():
        logits_b = model.forward(batch).float()
        for i, name in enumerate(names):
            pred = logits_b[i, p_lens[i] - 1 : lens[i] - 1].to(dev)
            ref = oracle_eval[name].to(dev)
            p_ref = F.softmax(ref, dim=-1)
            kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
            kl_sum += float(kl.sum().item())
            top1_ok += int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
            kl_cnt += int(kl.numel())

        held_kl_sum, held_top1, held_cnt = 0.0, 0, 0
        if heldout_ids is not None and heldout_ids.shape[0] >= 4:
            hb = model.forward(heldout_ids[:4]).float()
            for r in range(4):
                pred = hb[r, :-1].to(dev)
                ref = oracle_held[r].to(dev)
                p_ref = F.softmax(ref, dim=-1)
                kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                held_kl_sum += float(kl.sum().item())
                held_top1 += int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                held_cnt += int(kl.numel())

    return {
        "kld_noise_eval": round(kl_sum / max(1, kl_cnt), 8),
        "same_top_token_noise_eval_pct": round(top1_ok / max(1, kl_cnt) * 100.0, 4),
        "kld_noise_held": round(held_kl_sum / max(1, held_cnt), 8) if held_cnt else 0.0,
        "same_top_token_noise_held_pct": round(held_top1 / max(1, held_cnt) * 100.0, 4) if held_cnt else 100.0,
    }


def selfquant_composite_loss(
    kl: float,
    eta_0: float,
    n_10: int,
    n_tokens: int,
    j_router: float,
    mu: float = 0.5,
    nu: float = 0.25,
) -> float:
    """G38 SelfQuant composite predicate: L = (KL - eta_0) + mu*(n_10/N) + nu*(1 - J_router)."""
    return round((kl - eta_0) + mu * (n_10 / max(1, n_tokens)) + nu * (1.0 - j_router), 6)


def capture_router_and_qsa(m_obj: Any, heldout_ids: Any) -> tuple[dict[int, Any], dict[int, Any]]:
    """Capture per-layer router logits and QSA 512-block top-k selections on a single loaded model."""
    import torch

    captured_r: dict[int, list[Any]] = {}
    captured_qsa: dict[int, Any] = {}
    origs = []
    for mod in m_obj.modules:
        if hasattr(mod, "mlp") and hasattr(mod.mlp, "routing_fn"):
            mlp = mod.mlp
            L = mod.layer_idx
            orig_fn = mlp.routing_fn
            origs.append((mlp, "routing_fn", orig_fn))

            def _mk_r(li: int, fn: Any):
                def _hook(bsz: int, rcfg: Any, z: Any, params: dict):
                    sel, rw = fn(bsz, rcfg, z, params)
                    gt = rcfg.gate_tensor.float()
                    logits = (z.float() @ gt) if gt.shape[0] == z.shape[-1] else (z.float() @ gt.T)
                    captured_r.setdefault(li, []).append(logits.detach().cpu())
                    return sel, rw
                return _hook

            mlp.routing_fn = _mk_r(L, orig_fn)
        idxr = getattr(getattr(mod, "attn", None), "qsa_indexer", None)
        if idxr is not None:
            L = mod.layer_idx
            orig_sa = idxr.sparse_attend_nc
            origs.append((idxr, "sparse_attend_nc", orig_sa))

            def _mk_qsa(li: int, id_mod: Any, fn: Any):
                def _hook_sa(attn: Any, q: Any, k: Any, v: Any, q_idx: Any, pooled: Any):
                    seq = q.shape[1]
                    thresh = id_mod.sparse_threshold()
                    if seq > thresh and li not in captured_qsa:
                        scores = id_mod.block_scores(q_idx[:, thresh:], pooled)
                        nb = pooled.shape[1]
                        abs_pos = torch.arange(thresh, seq, device=scores.device)
                        nb_q = (abs_pos + 1) // id_mod.compress_ratio
                        block_j = torch.arange(nb, device=scores.device)
                        scores = scores.masked_fill(block_j.unsqueeze(0) >= nb_q.unsqueeze(1), -torch.inf)
                        kk = min(id_mod.block_topk, nb)
                        captured_qsa[li] = scores.topk(kk, dim=-1).indices[0].detach().cpu()
                    return fn(attn, q, k, v, q_idx, pooled)
                return _hook_sa

            idxr.sparse_attend_nc = _mk_qsa(L, idxr, orig_sa)

    with torch.no_grad():
        for r in range(min(2, heldout_ids.shape[0])):
            m_obj.forward(heldout_ids[r : r + 1, :512])
        if heldout_ids.shape[0] >= 3:
            long_inp = heldout_ids[:3].reshape(1, -1)[:, :3072]
            if long_inp.shape[1] > 2051:
                m_obj.forward(long_inp)
    for obj, attr, fn in origs:
        setattr(obj, attr, fn)
    return {li: torch.cat(vs, dim=0) for li, vs in captured_r.items()}, captured_qsa


def compare_router_and_qsa(
    ref_cap: tuple[dict[int, Any], dict[int, Any]],
    cand_cap: tuple[dict[int, Any], dict[int, Any]],
    dev: Any = None,
) -> dict[str, Any]:
    """Compare captured router logits (KL + top-8 Jaccard <0.95 flags) & QSA 512-block top-k Jaccard."""
    import torch
    import torch.nn.functional as F

    if dev is None:
        dev = torch.device("cuda:0")
    ref_r, ref_qsa = ref_cap
    cand_r, cand_qsa = cand_cap
    kls, jaccards, overlaps = [], [], []
    flagged_lt_095 = []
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
        overlaps.append(float((inter / 8.0).mean().item()))
        if jac < 0.95:
            flagged_lt_095.append({"layer": li, "top8_jaccard": round(jac, 4)})

    qsa_jaccards = {}
    for li in sorted(ref_qsa):
        if li in cand_qsa:
            a, b = ref_qsa[li].to(dev), cand_qsa[li].to(dev)
            inter = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(dim=-1).float().sum(dim=-1)
            kk = float(a.shape[-1])
            qsa_jaccards[li] = round(float((inter / (2.0 * kk - inter)).mean().item()), 4)

    return {
        "mean_router_kl": round(sum(kls) / max(1, len(kls)), 6),
        "max_router_kl": round(max(kls) if kls else 0.0, 6),
        "mean_top8_jaccard": round(sum(jaccards) / max(1, len(jaccards)), 4),
        "min_top8_jaccard": round(min(jaccards) if jaccards else 0.0, 4),
        "mean_top8_overlap_pct": round(sum(overlaps) / max(1, len(overlaps)) * 100.0, 2),
        "flagged_layers_lt_095": flagged_lt_095,
        "qsa_mean_512block_jaccard": round(sum(qsa_jaccards.values()) / max(1, len(qsa_jaccards)), 4) if qsa_jaccards else None,
        "qsa_per_layer_jaccard": qsa_jaccards,
    }


def measure_router_and_qsa_drift(
    fp8_model: Any,
    q_model: Any,
    heldout_ids: Any,
    dev: Any = None,
) -> dict[str, Any]:
    """H5/C15: Measure per-layer router KL, top-8 Jaccard (<0.95 flagged), and QSA 512-block top-k overlap."""
    return compare_router_and_qsa(
        capture_router_and_qsa(fp8_model, heldout_ids),
        capture_router_and_qsa(q_model, heldout_ids),
        dev=dev,
    )


def measure_router_kl_drift(fp8_model: Any, q_model: Any, heldout_ids: Any, dev: Any = None) -> dict[str, Any]:
    return measure_router_and_qsa_drift(fp8_model, q_model, heldout_ids, dev)


def measure_gdn_state_error_512_32k(fp8_model: Any, heldout_ids: Any, dev: Any = None) -> dict[str, Any]:
    """C11 / EXP-061b: Measure GDN state Frobenius rel-error ||S_q - S_fp32||_F / ||S_fp32||_F at 512 & 32k."""
    import torch

    if dev is None:
        dev = torch.device("cuda:0")
    gdn_mod = next(m for m in fp8_model.modules if hasattr(m, "attn") and hasattr(m.attn, "qkv_proj"))
    la = gdn_mod.attn
    cap: dict[str, Any] = {}
    origs = []
    for pname in ("qkv_proj", "a_proj", "b_proj"):
        sub = getattr(la, pname, None)
        if sub is not None:
            orig_fn = sub.forward
            origs.append((sub, orig_fn))

            def _mk(pn: str, fn: Any):
                def _hk(x: Any, params: dict, out_dtype: Any = None):
                    y = fn(x, params, out_dtype)
                    if pn not in cap:
                        cap[pn] = y.detach().float()
                    return y
                return _hk

            sub.forward = _mk(pname, orig_fn)

    with torch.no_grad():
        fp8_model.forward(heldout_ids[0:1, :512])
    for sub, fn in origs:
        sub.forward = fn

    if "qkv_proj" not in cap:
        return {"note": "L0 qkv_proj capture unavailable"}
    nk, nv = int(la.num_k_heads), int(la.num_v_heads)
    dk, dv = int(la.k_head_dim), int(la.v_head_dim)
    qkv = cap["qkv_proj"][0]
    k = torch.nn.functional.normalize(qkv[:, nk * dk : 2 * nk * dk].view(512, nk, dk), dim=-1)
    k = k.repeat_interleave(nv // nk, dim=1).to(dev)
    v = qkv[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(512, nv, dv).to(dev)
    a = cap["a_proj"][0].to(dev) if "a_proj" in cap else torch.zeros(512, nv, device=dev)
    b = cap["b_proj"][0].to(dev) if "b_proj" in cap else torch.zeros(512, nv, device=dev)
    a_log = getattr(la, "a_log", None)
    dt_b = getattr(la, "dt_bias", None)
    if a_log is not None and dt_b is not None:
        g_decay = torch.exp(-torch.exp(a_log.float().to(dev)) * torch.nn.functional.softplus(a + dt_b.float().to(dev)))
    else:
        g_decay = torch.exp(-torch.nn.functional.softplus(a).clamp(max=6.0) * 0.1)
    beta = torch.sigmoid(b)

    def _sim(mode: str, steps: int) -> float:
        s_fp = torch.zeros((nv, dk, dv), dtype=torch.float32, device=dev)
        s_q = torch.zeros_like(s_fp)
        for t in range(steps):
            idx = t % 512
            kt, vt = k[idx], v[idx]
            gt, bt = g_decay[idx].view(nv, 1, 1), beta[idx].view(nv, 1)
            pred_fp = torch.bmm(s_fp.transpose(1, 2), kt.unsqueeze(-1)).squeeze(-1)
            s_fp = gt * s_fp + torch.einsum("hd,he->hde", kt, bt * (vt - pred_fp))
            pred_q = torch.bmm(s_q.transpose(1, 2), kt.unsqueeze(-1)).squeeze(-1)
            s_q = gt * s_q + torch.einsum("hd,he->hde", kt, bt * (vt - pred_q))
            if mode == "bf16":
                s_q = s_q.bfloat16().float()
            elif mode == "int8":
                sc = (s_q.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
                s_q = (s_q / sc).round().clamp(-127, 127) * sc
        return float((s_q - s_fp).norm() / s_fp.norm().clamp(min=1e-8))

    res = {}
    for mode in ("bf16", "int8"):
        e512 = _sim(mode, 512)
        e32k = _sim(mode, 32768)
        res[mode] = {
            "rel_err_512": round(e512, 6),
            "rel_err_32k": round(e32k, 6),
            "drift_ratio_32k_over_512": round(e32k / max(e512, 1e-8), 2),
        }
    return res
