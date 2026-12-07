#!/usr/bin/env python3
"""Pillar 1 (Decode C1/C2/C3/S1/S2/DEC_GEO, P1..P3/T3) & Pillar 3 (Prefill + Prefix Reuse)."""
from __future__ import annotations

import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from e2e_client import TensorFoldClient, sha256_prefix

PROMPTS_CODE = [
    "Write a complete Python B-tree with insert, search, delete, and tests.",
    "Write a tiny JSON parser in Go from scratch.",
    "Write a red-black tree insert routine in C.",
]

PROMPTS_SAMPLED = [
    "Design a fault-tolerant Raft-backed task queue in Rust with lease renewal.",
    "Analyze PCIe Gen5 DMA overlap vs NVLink bandwidth bottlenecks in sparse MoE inference.",
]

PROSE_PROMPT = "Explain why the sky is blue in a few paragraphs."
AGENT_PROMPTS = [
    "Summarize trade-offs between block-FP8 and INT8 recurrent state compression.",
    "Outline a minimal CUDA graph capture pipeline for static-shape decoder steps.",
    "Contrast prefix-caching KV blocks with linear-attention recurrent checkpoints.",
]


def _geomean(vals: list[float]) -> float:
    pos = [max(1e-6, float(v)) for v in vals]
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _run_bucket(
    client: TensorFoldClient,
    model: str,
    prompts: list[str],
    seeds: list[int],
    *,
    max_tokens: int,
    temperature: float,
    top_k: int,
    thinking: bool,
    reps: int,
    draft: bool | None = True,
) -> tuple[float, str, str]:
    tps_runs: list[float] = []
    first_sha = ""
    first_tok_sha = ""
    ctk = {"enable_thinking": thinking}
    for rep in range(reps):
        t0 = time.perf_counter()
        if len(prompts) == 1:
            r = client.chat(
                [{"role": "user", "content": prompts[0]}],
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                seed=seeds[0],
                draft=draft,
                chat_template_kwargs=ctk,
                reasoning_effort="medium" if thinking else "none",
            )
            replies = [r]
        else:
            with ThreadPoolExecutor(max_workers=len(prompts)) as ex:
                futs = [
                    ex.submit(
                        client.chat,
                        [{"role": "user", "content": p}],
                        model=model,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        seed=s,
                        draft=draft,
                        chat_template_kwargs=ctk,
                        reasoning_effort="medium" if thinking else "none",
                    )
                    for p, s in zip(prompts, seeds)
                ]
                replies = [f.result() for f in futs]
        dt = max(1e-6, time.perf_counter() - t0)
        tot_ct = sum(max(1, r.completion_tokens) for r in replies)
        tps_runs.append(tot_ct / dt)
        if rep == 0 and replies:
            first_sha = sha256_prefix(replies[0].content + "\x00" + replies[0].reasoning_content, 12)
            first_tok_sha = replies[0].token_sha256
    return round(statistics.median(tps_runs), 2), first_sha, first_tok_sha


def run_decode_suite(
    client: TensorFoldClient,
    model: str,
    *,
    max_tokens: int = 128,
    reps: int = 2,
    include_9bucket: bool = True,
    draft: bool | None = True,
) -> dict[str, Any]:
    """Run C1/C2/C3/S1/S2 (DEC_GEO) and optional P1/P2/P3/T3 (climb_geo)."""
    client.chat(
        [{"role": "user", "content": "Say OK."}],
        model=model,
        max_tokens=8,
        temperature=0.0,
        seed=1,
        reasoning_effort="none",
    )
    c1, c1_sha, c1_tok_sha = _run_bucket(client, model, PROMPTS_CODE[:1], [201], max_tokens=max_tokens, temperature=0.0, top_k=1, thinking=False, reps=reps, draft=draft)
    c2, _, _ = _run_bucket(client, model, PROMPTS_CODE[:2], [201, 202], max_tokens=max_tokens, temperature=0.0, top_k=1, thinking=False, reps=reps, draft=draft)
    c3, _, _ = _run_bucket(client, model, PROMPTS_CODE[:3], [201, 202, 203], max_tokens=max_tokens, temperature=0.0, top_k=1, thinking=False, reps=reps, draft=draft)
    s1, _, _ = _run_bucket(client, model, PROMPTS_SAMPLED[:1], [301], max_tokens=max_tokens, temperature=0.7, top_k=20, thinking=False, reps=reps, draft=draft)
    s2, _, _ = _run_bucket(client, model, PROMPTS_SAMPLED[:2], [301, 302], max_tokens=max_tokens, temperature=0.7, top_k=20, thinking=False, reps=reps, draft=draft)
    dec_geo = round(_geomean([c1, c2, c3, s1, s2]), 2)
    out: dict[str, Any] = {
        "C1": c1, "C2": c2, "C3": c3, "S1": s1, "S2": s2,
        "DEC_GEO": dec_geo, "C1_SHA": c1_sha, "C1_TOKEN_SHA256": c1_tok_sha,
    }
    if include_9bucket:
        p1, _, _ = _run_bucket(client, model, [PROSE_PROMPT], [1000], max_tokens=max_tokens, temperature=0.0, top_k=1, thinking=False, reps=reps, draft=draft)
        p2, _, _ = _run_bucket(client, model, [PROSE_PROMPT] * 2, [1000, 1001], max_tokens=max_tokens, temperature=0.0, top_k=1, thinking=False, reps=reps, draft=draft)
        p3, _, _ = _run_bucket(client, model, [PROSE_PROMPT] * 3, [1000, 1001, 1002], max_tokens=max_tokens, temperature=0.0, top_k=1, thinking=False, reps=reps, draft=draft)
        s3, _, _ = _run_bucket(client, model, [PROSE_PROMPT] * 3, [1000, 1001, 1002], max_tokens=max_tokens, temperature=0.7, top_k=20, thinking=False, reps=reps, draft=draft)
        t3, _, _ = _run_bucket(client, model, AGENT_PROMPTS, [1000, 1001, 1002], max_tokens=max_tokens, temperature=0.0, top_k=1, thinking=True, reps=reps, draft=draft)
        climb_geo = round(_geomean([p1, p2, p3, c1, c2, c3, s1, s3, t3]), 2)
        out.update({"P1": p1, "P2": p2, "P3": p3, "S3": s3, "T3": t3, "climb_geo": climb_geo})
    return out


def make_salted_prefill_prompt(target_tokens: int, salt: str) -> str:
    unit = "Telemetry frame records thermal flux across turbine blade sections. "
    approx_chars = max(64, int(target_tokens * 5))
    body = (unit * (approx_chars // len(unit) + 1))[:approx_chars]
    return f"SALT_{salt}: {body}\n\nReply with one word: OK."


def run_prefill_sweep(
    client: TensorFoldClient,
    model: str,
    sizes: tuple[int, ...] = (16384, 32768, 65536, 131072),
    *,
    salt_prefix: str = "",
) -> dict[str, Any]:
    """Run cold salted prefill sweep checking cached_tokens == 0 and positive prefill tok/s."""
    base_salt = salt_prefix or str(time.time_ns())
    results: dict[str, Any] = {}
    tps_list: list[float] = []
    for idx, sz in enumerate(sizes):
        prompt = make_salted_prefill_prompt(sz, f"{base_salt}_{idx}_{sz}")
        t0 = time.perf_counter()
        r = client.chat(
            [{"role": "user", "content": prompt}],
            model=model,
            max_tokens=2,
            temperature=0.0,
            seed=401 + idx,
            reasoning_effort="none",
        )
        dt = max(1e-6, time.perf_counter() - t0)
        eff = max(1, r.prompt_tokens - r.cached_tokens)
        tps = round(eff / dt, 1)
        tps_list.append(tps)
        results[str(sz)] = {
            "prompt_tokens": r.prompt_tokens,
            "cached_tokens": r.cached_tokens,
            "sec": round(dt, 4),
            "tok_s": tps,
            "ok_text": r.content.strip(),
        }
    return {"buckets": results, "prefill_geo": round(_geomean(tps_list), 1)}


def run_prompt_reuse(
    client: TensorFoldClient,
    model: str,
    *,
    prefix_tokens: int = 2048,
    turns: int = 4,
    interleave_other: bool = False,
    min_reuse: float = 0.90,
) -> dict[str, Any]:
    """Run multi-turn prefix reuse test (optionally interleaved with --other subagent)."""
    sys_unit = "Follow strict JSON and Python verification rules without hallucinating external paths. "
    sys_prompt = (sys_unit * max(10, (1500 * 3) // len(sys_unit)))[:1500 * 3]
    user_unit = "Archive segment describes MoE routing weights, KV quantization blocks, and latency budgets. "
    user_blob = (user_unit * max(10, (prefix_tokens * 3) // len(user_unit)))[:prefix_tokens * 3]
    salt = f"REUSE_{time.time_ns()}"
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": f"{salt} {sys_prompt}"},
        {"role": "user", "content": f"{user_blob}\nSummarize segment 0 briefly."},
    ]
    r0 = client.chat(msgs, model=model, max_tokens=24, temperature=0.0, seed=500, reasoning_effort="none")
    msgs.append({"role": "assistant", "content": r0.content or "OK"})

    ratios: list[float] = []
    for t in range(1, turns + 1):
        if interleave_other:
            other_msgs = [
                {"role": "system", "content": f"{salt} {sys_prompt}"},
                {"role": "user", "content": f"Side check {t}: Reply with one word: OK."},
            ]
            client.chat(other_msgs, model=model, max_tokens=8, temperature=0.0, seed=600 + t, reasoning_effort="none")
        msgs.append({"role": "user", "content": f"Turn {t}: Reply with one word: OK."})
        rt = client.chat(msgs, model=model, max_tokens=8, temperature=0.0, seed=500 + t, reasoning_effort="none")
        ratio = rt.cached_tokens / max(1, rt.prompt_tokens)
        ratios.append(round(ratio, 4))
        msgs.append({"role": "assistant", "content": rt.content or "OK"})

    passed = all(x >= min_reuse for x in ratios)
    return {"cold_cached": r0.cached_tokens, "turn_ratios": ratios, "min_ratio": min(ratios), "passed": passed}
