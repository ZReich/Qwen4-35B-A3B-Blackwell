#!/usr/bin/env python3
"""Live TensorFold sm_120 eta_0, full-vocab KLD_net, McNemar, router Jaccard, GDN RMS & HTTP smoke gate."""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np


TAIL_MASK_THRESHOLD = -1e30


def _exact_mcnemar_p(n_10: int, n_01: int) -> float:
    if n_10 < 0 or n_01 < 0:
        raise ValueError(f"Discordant counts must be non-negative: n_10={n_10}, n_01={n_01}")
    n = n_10 + n_01
    if n == 0:
        return 1.0
    k = min(n_10, n_01)
    log_half_n = -n * math.log(2.0)
    lgamma_n1 = math.lgamma(n + 1)
    log_terms = [
        lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(k + 1)
    ]
    max_lt = max(log_terms)
    tot = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return min(1.0, round(2.0 * tot, 6))


def _write_prompts_bin(path: Path, seqs: list[list[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<I", len(seqs)))
        for seq in seqs:
            f.write(struct.pack("<I", len(seq)))
            f.write(struct.pack(f"<{len(seq)}I", *seq))


def _load_bf16_logits(path: Path, n_prompts: int, vocab: int = 248320) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint16)
    expected = n_prompts * vocab
    if raw.size != expected:
        raise ValueError(f"{path}: expected {expected} u16 values, got {raw.size}")
    u32 = raw.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(n_prompts, vocab)


def _kld_and_stt(ref: np.ndarray, cand: np.ndarray, targets: list[int] | None = None) -> dict[str, Any]:
    # Compute in float64 per row to match exact logsumexp
    if ref.ndim != 2 or cand.ndim != 2 or ref.shape != cand.shape:
        raise ValueError(f"Expected matching 2D logit arrays, got {ref.shape} vs {cand.shape}")
    n = ref.shape[0]
    if n == 0:
        raise ValueError("Cannot compute KLD on empty logit arrays (n == 0)")
    klds = np.empty(n, dtype=np.float64)
    finite_klds: list[float] = []
    same_top = 0
    valid_top_rows = 0
    top5_overlap_sum = 0.0
    top5_jacc_sum = 0.0
    cand_in_ref_top5 = 0
    ref_in_cand_top5 = 0
    thin_tot = 0
    thin_same = 0
    n_10 = 0
    n_01 = 0
    n_cc = 0
    n_ww = 0
    nan_rows = 0
    inf_rows = 0
    tail_masked_rows = 0
    tail_masked_entries = 0
    for i in range(n):
        r = ref[i].astype(np.float64)
        c = cand[i].astype(np.float64)
        row_tail = int(np.count_nonzero((r <= TAIL_MASK_THRESHOLD) | (c <= TAIL_MASK_THRESHOLD)))
        if row_tail > 0:
            tail_masked_rows += 1
            tail_masked_entries += row_tail
        if (
            np.isnan(r).any()
            or np.isnan(c).any()
            or np.isposinf(r).any()
            or np.isposinf(c).any()
            or np.isneginf(r).all()
            or np.isneginf(c).all()
        ):
            nan_rows += 1
            klds[i] = math.nan
            continue
        rm = float(np.max(r))
        cm = float(np.max(c))
        rlse = rm + math.log(float(np.exp(r - rm).sum()))
        clse = cm + math.log(float(np.exp(c - cm).sum()))
        log_pr = r - rlse
        log_pc = c - clse
        pr = np.exp(log_pr)
        c_neginf = np.isneginf(c)
        if c_neginf.any() and np.any(pr[c_neginf] > 0.0):
            inf_rows += 1
            klds[i] = math.inf
        else:
            mask = pr > 0.0
            diff = np.zeros_like(pr)
            diff[mask] = pr[mask] * (log_pr[mask] - log_pc[mask])
            val = float(np.sum(diff))
            klds[i] = val
            if math.isfinite(val):
                finite_klds.append(val)
            else:
                inf_rows += 1
        r_top = int(np.argmax(r))
        c_top = int(np.argmax(c))
        valid_top_rows += 1
        if r_top == c_top:
            same_top += 1
        k5 = min(5, r.shape[0])
        r_top5 = set(int(x) for x in np.argpartition(r, -k5)[-k5:])
        c_top5 = set(int(x) for x in np.argpartition(c, -k5)[-k5:])
        inter5 = len(r_top5 & c_top5)
        union5 = len(r_top5 | c_top5)
        top5_overlap_sum += inter5 / max(1, k5)
        top5_jacc_sum += inter5 / max(1, union5)
        if c_top in r_top5:
            cand_in_ref_top5 += 1
        if r_top in c_top5:
            ref_in_cand_top5 += 1
        r_part = np.partition(r, -2)
        margin = float(r_part[-1] - r_part[-2])
        if margin < 0.5:
            thin_tot += 1
            if r_top == c_top:
                thin_same += 1
        if targets is not None and i < len(targets) and targets[i] >= 0:
            t = targets[i]
            r_ok = r_top == t
            c_ok = c_top == t
            if r_ok and not c_ok:
                n_10 += 1
            elif not r_ok and c_ok:
                n_01 += 1
            elif r_ok and c_ok:
                n_cc += 1
            else:
                n_ww += 1
    nonfinite_rows = nan_rows + inf_rows
    all_finite = nonfinite_rows == 0 and len(finite_klds) == n
    out: dict[str, Any] = {
        "count": n,
        "kld_mean": round(float(np.mean(klds)), 6) if all_finite else None,
        "kld_max": round(float(np.max(klds)), 6) if all_finite else None,
        "kld_finite": all_finite,
        "nonfinite_rows": nonfinite_rows,
        "nan_rows": nan_rows,
        "inf_rows": inf_rows,
        "tail_masked_rows": tail_masked_rows,
        "tail_masked_entries": tail_masked_entries,
        "tail_masked_warning": tail_masked_rows > 0,
        "same_top_token_pct": round(same_top / max(1, n) * 100.0, 4),
        "top_5_overlap_pct": round(top5_overlap_sum / max(1, valid_top_rows) * 100.0, 4),
        "top_5_jaccard": round(top5_jacc_sum / max(1, valid_top_rows), 6),
        "cand_top1_in_ref_top5_pct": round(cand_in_ref_top5 / max(1, valid_top_rows) * 100.0, 4),
        "ref_top1_in_cand_top5_pct": round(ref_in_cand_top5 / max(1, valid_top_rows) * 100.0, 4),
        "thin_margin_count": thin_tot,
        "thin_margin_stt_pct": round(thin_same / max(1, thin_tot) * 100.0, 4) if thin_tot else 100.0,
    }
    if not all_finite and finite_klds:
        out["kld_mean_finite_only"] = round(float(np.mean(finite_klds)), 6)
    if targets is not None:
        out["mcnemar"] = {
            "n_10_degraded": n_10,
            "n_01_improved": n_01,
            "n_cc": n_cc,
            "n_ww": n_ww,
            "exact_p": _exact_mcnemar_p(n_10, n_01),
        }
    return out


def _load_router(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        hdr = f.read(12)
        layers, toks, top_k = struct.unpack("<3I", hdr)
        arr = np.frombuffer(f.read(), dtype=np.int32)
    return arr.reshape(layers, toks, top_k)


def _router_jaccard(ref_path: Path, cand_path: Path) -> dict[str, Any]:
    ref = _load_router(ref_path)
    cand = _load_router(cand_path)
    if ref.shape != cand.shape:
        raise ValueError(f"Router shape mismatch: {ref.shape} vs {cand.shape}")
    layers, toks, top_k = ref.shape
    per_layer = []
    for l in range(layers):
        j_sum = 0.0
        ov_sum = 0.0
        for t in range(toks):
            sr = set(int(x) for x in ref[l, t])
            sc = set(int(x) for x in cand[l, t])
            inter = len(sr & sc)
            union = len(sr | sc)
            j_sum += inter / max(1, union)
            ov_sum += inter / max(1, top_k)
        per_layer.append({"layer": l, "jaccard": round(j_sum / toks, 6), "overlap": round(ov_sum / toks, 6)})
    j_vals = [x["jaccard"] for x in per_layer]
    return {
        "layers": layers,
        "tokens": toks,
        "mean_jaccard": round(sum(j_vals) / len(j_vals), 6),
        "min_jaccard": round(min(j_vals), 6),
        "min_layer": min(per_layer, key=lambda x: x["jaccard"])["layer"],
        "mean_overlap_pct": round(sum(x["overlap"] for x in per_layer) / len(per_layer) * 100.0, 2),
        "per_layer": per_layer,
    }


def _load_gdn(path: Path) -> dict[tuple[int, int], np.ndarray]:
    out: dict[tuple[int, int], np.ndarray] = {}
    with path.open("rb") as f:
        while True:
            hdr = f.read(16)
            if not hdr:
                break
            pi, li, is_i8, nbytes = struct.unpack("<4I", hdr)
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise ValueError(f"{path}: truncated GDN record")
            if is_i8:
                # 32*128*128 i8 + align16 + 32*128 f32 scales
                q_len = 32 * 128 * 128
                q = np.frombuffer(raw[:q_len], dtype=np.int8).reshape(32 * 128, 128).astype(np.float64)
                sc_off = ((q_len + 15) // 16) * 16
                sc = np.frombuffer(raw[sc_off : sc_off + 32 * 128 * 4], dtype=np.float32).reshape(32 * 128, 1).astype(np.float64)
                arr = (q * sc).reshape(-1)
            else:
                arr = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
            out[(pi, li)] = arr
    return out


def _gdn_rel_error(ref_path: Path, cand_path: Path) -> dict[str, Any]:
    ref = _load_gdn(ref_path)
    cand = _load_gdn(cand_path)
    by_prompt: dict[int, list[float]] = {}
    for key, r in ref.items():
        c = cand[key]
        diff_rms = float(np.sqrt(np.mean((r - c) ** 2)))
        ref_rms = float(np.sqrt(np.mean(r**2)))
        rel = diff_rms / max(ref_rms, 1e-12)
        by_prompt.setdefault(key[0], []).append(rel)
    summary = {}
    for pi, vals in sorted(by_prompt.items()):
        summary[f"prompt_{pi}"] = {
            "layers": len(vals),
            "mean_rel_rms": round(sum(vals) / len(vals), 8),
            "max_rel_rms": round(max(vals), 8),
        }
    return summary


def _load_tokenizer(model_dir: str) -> Any:
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    except Exception:
        from tokenizers import Tokenizer

        m = Path(model_dir)
        cand = m / "tokenizer.json"
        if not cand.is_file():
            cand = m / "tokenizer-compat" / "tokenizer.json"
        if not cand.is_file():
            raise FileNotFoundError(f"Neither AutoTokenizer nor tokenizer.json usable under {model_dir}")
        raw = Tokenizer.from_file(str(cand))

        class _TokAdapter:
            def __init__(self, t: Tokenizer) -> None:
                self._t = t

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return list(self._t.encode(text, add_special_tokens=add_special_tokens).ids)

            def decode(self, ids: list[int]) -> str:
                return self._t.decode(ids)

        return _TokAdapter(raw)


def cmd_build_prompts(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import frontier_b2_common as b2
    import quant_qwen4_eval as qe

    tok = _load_tokenizer(args.model)
    data = b2.build_disjoint_eval_and_cal(tok, args.cal_dir, n_cal_seqs=48, cal_seq_len=512)
    eval_40 = data["eval_40"]  # [40, 512]
    mcnemar_items = data["mcnemar_items"]  # 120 items

    logit_seqs: list[list[int]] = []
    targets: list[int] = []
    tags: list[str] = []

    # 1. EVAL_ITEMS continuation positions (sampled stride 4 -> ~107 positions, target = next token)
    for name, prompt, cont in qe.EVAL_ITEMS:
        p_ids = tok.encode(prompt, add_special_tokens=False)
        c_ids = tok.encode(cont, add_special_tokens=False)
        for j in range(0, len(c_ids), 4):
            logit_seqs.append(p_ids + c_ids[:j])
            targets.append(c_ids[j])
            tags.append(f"eval:{name}:{j}")

    # 2. eval_40 (40 chunks x 6 prefix positions = 240 positions)
    for ci in range(eval_40.shape[0]):
        chunk = [int(x) for x in eval_40[ci].tolist()]
        for pos in (128, 200, 256, 320, 384, 448):
            logit_seqs.append(chunk[:pos])
            targets.append(chunk[pos])
            tags.append(f"eval40:c{ci:02d}:{pos}")

    # 3. 120 McNemar items (predicting first answer token + mid answer token = 120 positions)
    for item_id, cat, prompt, cont in mcnemar_items:
        p_ids = tok.encode(prompt, add_special_tokens=False)
        c_ids = tok.encode(cont, add_special_tokens=False)
        logit_seqs.append(p_ids)
        targets.append(c_ids[0] if c_ids else -1)
        tags.append(f"mc:{item_id}:{cat}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_prompts_bin(out_dir / "prompts_logits.bin", logit_seqs)
    (out_dir / "prompts_logits_meta.json").write_text(
        json.dumps({"count": len(logit_seqs), "targets": targets, "tags": tags}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Router probe: 128 tokens from eval_40[0]
    router_seq = [int(x) for x in eval_40[0, :128].tolist()]
    _write_prompts_bin(out_dir / "prompts_router.bin", [router_seq])

    # GDN probe: 512 tokens + 32768 tokens from disjoint eval_40 + cal_ids
    seq_512 = [int(x) for x in eval_40[0].tolist()]
    pool_ids = [int(x) for x in eval_40.reshape(-1).tolist()] + [int(x) for x in data["cal_ids"].reshape(-1).tolist()]
    assert len(pool_ids) >= 32768, f"Need >= 32768 pool tokens, got {len(pool_ids)}"
    seq_32k = pool_ids[:32768]
    _write_prompts_bin(out_dir / "prompts_gdn.bin", [seq_512, seq_32k])
    print(f"Built prompts: logits={len(logit_seqs)}, router=128, gdn=[512, 32768] -> {out_dir}")


def cmd_analyze_eta0(args: argparse.Namespace) -> None:
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    n = int(meta["count"])
    targets = meta["targets"]
    det_b1 = _load_bf16_logits(Path(args.det_b1), n)
    prod_b1 = _load_bf16_logits(Path(args.prod_b1), n)
    prod_b4 = _load_bf16_logits(Path(args.prod_b4), n)
    prod_b8 = _load_bf16_logits(Path(args.prod_b8), n)

    m_splitk = _kld_and_stt(det_b1, prod_b1, targets)
    m_b4_vs_b1 = _kld_and_stt(prod_b1, prod_b4, targets)
    m_b8_vs_b1 = _kld_and_stt(prod_b1, prod_b8, targets)
    m_b8_vs_det = _kld_and_stt(det_b1, prod_b8, targets)

    for label, m in [
        ("prod_b1_vs_det", m_splitk),
        ("prod_b4_vs_prod_b1", m_b4_vs_b1),
        ("prod_b8_vs_prod_b1", m_b8_vs_b1),
        ("prod_b8_vs_det_b1", m_b8_vs_det),
    ]:
        if m["kld_mean"] is None or not math.isfinite(float(m["kld_mean"])):
            raise ValueError(f"Non-finite eta0 KLD in {label}: {m}")

    eta0 = max(m_splitk["kld_mean"], m_b4_vs_b1["kld_mean"], m_b8_vs_b1["kld_mean"], m_b8_vs_det["kld_mean"])
    stt_noise = min(
        m_splitk["same_top_token_pct"],
        m_b4_vs_b1["same_top_token_pct"],
        m_b8_vs_b1["same_top_token_pct"],
        m_b8_vs_det["same_top_token_pct"],
    )
    payload: dict[str, Any] = {
        "milestone": "MQ3A",
        "chip": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (sm_120)",
        "engine": "TensorFold (qwen4-blackwell-quant + M3-R1)",
        "checkpoint_id": "Qwen/Qwen4-35B-A3B-FP8",
        "logit_source": "native_full_vocab_248320",
        "prompt_count": n,
        "arms": {
            "det_b1": {"deterministic_splitk": 1, "parallel": 1},
            "prod_b1_vs_det": {"deterministic_splitk": 0, "parallel": 1, **m_splitk},
            "prod_b4_vs_prod_b1": {"deterministic_splitk": 0, "parallel": 4, **m_b4_vs_b1},
            "prod_b8_vs_prod_b1": {"deterministic_splitk": 0, "parallel": 8, **m_b8_vs_b1},
            "prod_b8_vs_det_b1": {"deterministic_splitk": 0, "parallel": 8, **m_b8_vs_det},
        },
        "eta_0_selected": round(eta0, 6),
        "same_top_token_noise_pct": round(stt_noise, 4),
        "graph_toggle_pending_mq3b": True,
    }
    if args.http_logprobs_json:
        payload["http_logprobs_parity"] = json.loads(Path(args.http_logprobs_json).read_text(encoding="utf-8"))
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"eta_0_selected": payload["eta_0_selected"], "stt_noise_pct": payload["same_top_token_noise_pct"]}))


def _kld_net_fields(res: dict[str, Any], eta0: float) -> dict[str, Any]:
    km = res.get("kld_mean")
    if km is None or not math.isfinite(float(km)):
        return {"kld_net": None, "kld_net_raw": None}
    raw_net = float(km) - eta0
    return {
        "kld_net": round(max(0.0, raw_net), 6),
        "kld_net_raw": round(raw_net, 6),
    }


def cmd_analyze_eval(args: argparse.Namespace) -> None:
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    n = int(meta["count"])
    targets = meta["targets"]
    tags = meta["tags"]
    ref = _load_bf16_logits(Path(args.ref_logits), n)
    cand = _load_bf16_logits(Path(args.cand_logits), n)
    eta0 = float(args.eta0)

    overall = _kld_and_stt(ref, cand, targets)
    overall.update(_kld_net_fields(overall, eta0))
    overall["eta_0"] = eta0

    # Slice breakdown (eval, eval40, mc)
    slices: dict[str, Any] = {}
    for prefix in ("eval:", "eval40:", "mc:"):
        idxs = [i for i, tg in enumerate(tags) if tg.startswith(prefix)]
        if idxs:
            sub_t = [targets[i] for i in idxs]
            sub = _kld_and_stt(ref[idxs], cand[idxs], sub_t)
            sub.update(_kld_net_fields(sub, eta0))
            slices[prefix.rstrip(":")] = sub

    out: dict[str, Any] = {"arm": args.arm, "overall": overall, "slices": slices}
    if args.router_ref and args.router_cand:
        out["router_top8"] = _router_jaccard(Path(args.router_ref), Path(args.router_cand))
    if args.gdn_ref and args.gdn_cand:
        out["gdn_state"] = _gdn_rel_error(Path(args.gdn_ref), Path(args.gdn_cand))
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    summary: dict[str, Any] = {
        "arm": args.arm,
        "kld": overall["kld_mean"],
        "kld_net": overall["kld_net"],
        "stt_pct": overall["same_top_token_pct"],
        "top_5_overlap_pct": overall["top_5_overlap_pct"],
        "top_5_jaccard": overall["top_5_jaccard"],
        "cand_top1_in_ref_top5_pct": overall["cand_top1_in_ref_top5_pct"],
    }
    if "eval" in slices:
        ev = slices["eval"]
        summary["eval_108"] = {
            "count": ev["count"],
            "kld": ev["kld_mean"],
            "kld_net": ev["kld_net"],
            "stt_pct": ev["same_top_token_pct"],
            "top_5_overlap_pct": ev["top_5_overlap_pct"],
            "top_5_jaccard": ev["top_5_jaccard"],
            "cand_top1_in_ref_top5_pct": ev["cand_top1_in_ref_top5_pct"],
        }
    print(json.dumps(summary))


def _post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def cmd_http_smoke(args: argparse.Namespace) -> None:
    base = args.url.rstrip("/")
    with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
        health_code = r.status
    with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as r:
        models_code = r.status

    # 1. /v1/completions with logprobs=20
    st_lp, res_lp = _post_json(
        f"{base}/v1/completions",
        {
            "model": args.model,
            "prompt": "Problem: Find 7^2 mod 100. Answer:",
            "max_tokens": 2,
            "temperature": 0.0,
            "logprobs": 20,
        },
    )
    ch0 = res_lp["choices"][0]
    lp_obj = ch0.get("logprobs") or {}
    top_lps = lp_obj.get("top_logprobs") or []
    lp_ok = st_lp == 200 and len(top_lps) >= 1 and len(top_lps[0]) == 20

    # 2. tool_choice: "required"
    st_tc, res_tc = _post_json(
        f"{base}/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Read /tmp/a.txt using the read_file tool."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ],
            "tool_choice": "required",
            "max_tokens": 128,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    tc_calls = res_tc["choices"][0]["message"].get("tool_calls") or []
    tc_ok = st_tc == 200 and len(tc_calls) >= 1 and tc_calls[0]["function"]["name"] == "read_file"

    # 3. response_format: json_schema
    st_js, res_js = _post_json(
        f"{base}/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Return JSON with answer=42 and ok=true."}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "reply",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "integer"}, "ok": {"type": "boolean"}},
                        "required": ["answer", "ok"],
                        "additionalProperties": False,
                    },
                },
            },
            "max_tokens": 64,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    js_obj = json.loads(res_js["choices"][0]["message"]["content"])
    js_ok = st_js == 200 and js_obj == {"answer": 42, "ok": True}

    out = {
        "health": health_code,
        "models": models_code,
        "logprobs20_ok": lp_ok,
        "logprobs20_top_count": len(top_lps[0]) if top_lps else 0,
        "tool_choice_required_ok": tc_ok,
        "tool_calls": tc_calls,
        "json_schema_ok": js_ok,
        "json_schema": js_obj,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out))
    if not (health_code == 200 and models_code == 200 and lp_ok and tc_ok and js_ok):
        sys.exit(1)


def _pair_details(
    ref_list: list[dict[str, Any]],
    cand_list: list[dict[str, Any]],
    key: str,
    prefix: str,
) -> list[tuple[str, bool, bool]]:
    if len(ref_list) != len(cand_list):
        raise ValueError(f"{prefix} length mismatch: ref={len(ref_list)} vs cand={len(cand_list)}")
    ref_ids = [r[key] for r in ref_list]
    if len(set(ref_ids)) != len(ref_ids):
        raise ValueError(f"Duplicate {key} in ref {prefix}")
    cand_ids = [c[key] for c in cand_list]
    if len(set(cand_ids)) != len(cand_ids):
        raise ValueError(f"Duplicate {key} in cand {prefix}")
    paired: list[tuple[str, bool, bool]] = []
    for idx, (r, c) in enumerate(zip(ref_list, cand_list)):
        if r[key] != c[key]:
            raise ValueError(f"{prefix} ID mismatch at index {idx}: ref={r[key]!r} vs cand={c[key]!r}")
        if ("kind" in r or "kind" in c) and r.get("kind") != c.get("kind"):
            raise ValueError(f"{prefix} kind mismatch for {r[key]!r}: ref={r.get('kind')!r} vs cand={c.get('kind')!r}")
        label = f"{prefix}_{r[key]}" if prefix in ("math", "code") else str(r[key])
        paired.append((label, bool(r["ok"]), bool(c["ok"])))
    return paired


def cmd_hard20_mcnemar(args: argparse.Namespace) -> None:
    ref_raw = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    cand_raw = json.loads(Path(args.cand).read_text(encoding="utf-8"))
    ref = ref_raw.get("eval", ref_raw)
    cand = cand_raw.get("eval", cand_raw)

    pairs: list[tuple[str, bool, bool]] = (
        _pair_details(ref["math_details"], cand["math_details"], "idx", "math")
        + _pair_details(ref["code_details"], cand["code_details"], "idx", "code")
        + _pair_details(ref["hard20_details"], cand["hard20_details"], "id", "hard20")
    )

    n_10 = [name for name, rok, cok in pairs if rok and not cok]
    n_01 = [name for name, rok, cok in pairs if not rok and cok]
    n_cc = sum(1 for _, rok, cok in pairs if rok and cok)
    n_ww = sum(1 for _, rok, cok in pairs if not rok and not cok)
    out = {
        "total_items": len(pairs),
        "ref_ok": sum(1 for _, rok, _ in pairs if rok),
        "cand_ok": sum(1 for _, _, cok in pairs if cok),
        "n_10_degraded": len(n_10),
        "n_01_improved": len(n_01),
        "n_cc": n_cc,
        "n_ww": n_ww,
        "exact_p": _exact_mcnemar_p(len(n_10), len(n_01)),
        "degraded_ids": n_10,
        "improved_ids": n_01,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("build-prompts")
    p1.add_argument("--model", required=True)
    p1.add_argument("--cal-dir", required=True)
    p1.add_argument("--out-dir", required=True)

    p2 = sub.add_parser("analyze-eta0")
    p2.add_argument("--meta", required=True)
    p2.add_argument("--det-b1", required=True)
    p2.add_argument("--prod-b1", required=True)
    p2.add_argument("--prod-b4", required=True)
    p2.add_argument("--prod-b8", required=True)
    p2.add_argument("--http-logprobs-json", default="")
    p2.add_argument("--out", required=True)

    p3 = sub.add_parser("analyze-eval")
    p3.add_argument("--arm", required=True)
    p3.add_argument("--meta", required=True)
    p3.add_argument("--ref-logits", required=True)
    p3.add_argument("--cand-logits", required=True)
    p3.add_argument("--eta0", type=float, required=True)
    p3.add_argument("--router-ref", default="")
    p3.add_argument("--router-cand", default="")
    p3.add_argument("--gdn-ref", default="")
    p3.add_argument("--gdn-cand", default="")
    p3.add_argument("--out", required=True)

    p4 = sub.add_parser("http-smoke")
    p4.add_argument("--url", required=True)
    p4.add_argument("--model", required=True)
    p4.add_argument("--out", required=True)

    p5 = sub.add_parser("hard20-mcnemar")
    p5.add_argument("--ref", required=True)
    p5.add_argument("--cand", required=True)
    p5.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "build-prompts":
        cmd_build_prompts(args)
    elif args.cmd == "analyze-eta0":
        cmd_analyze_eta0(args)
    elif args.cmd == "analyze-eval":
        cmd_analyze_eval(args)
    elif args.cmd == "http-smoke":
        cmd_http_smoke(args)
    elif args.cmd == "hard20-mcnemar":
        cmd_hard20_mcnemar(args)


if __name__ == "__main__":
    main()
