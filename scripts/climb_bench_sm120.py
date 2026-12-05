#!/usr/bin/env python3
"""Pinned-seed sm_120 Speed Climb Benchmark (Decode C1/C2/C3/S1/S2 + Salted Prefill)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS_CODE = [
    "Write a complete Python B-tree implementation with insert, search, delete, and unit tests.",
    "Write a complete JSON parser in Go from scratch supporting objects, arrays, strings, numbers, booleans, and null.",
    "Write a complete red-black tree implementation in C with left/right rotate, insert fixup, and traversal tests.",
]
PROMPTS_SAMPLED = [
    "Design a fault-tolerant distributed task queue architecture with Raft consensus, idempotent workers, dead-letter queues, and backpressure. Explain every component clearly.",
    "Write a detailed technical analysis of PCIe Gen5 DMA vs NVLink interconnects for tensor-parallel Mixture-of-Experts LLM inference, including latency, bandwidth, and all-gather scaling.",
]


def post(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temp: float,
    seed: int,
    thinking: bool = False,
    draft: bool = True,
    timeout: int = 3600,
) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "draft": draft,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    dt = time.perf_counter() - t0
    u = d.get("usage") or {}
    pt = u.get("prompt_tokens", 0)
    ct = u.get("completion_tokens", 0)
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    msg = d["choices"][0]["message"]
    txt = (msg.get("content") or "") + "\x00" + (msg.get("reasoning_content") or "")
    tf = d.get("tensorfold") or {}
    spec = d.get("speculative") or {}
    return {
        "pt": pt,
        "ct": ct,
        "cached": cached,
        "dt": dt,
        "tps": ct / dt if dt > 0 else 0.0,
        "sha": hashlib.sha256(txt.encode("utf-8")).hexdigest()[:12],
        "tf": tf,
        "spec": spec,
    }


def run_batch(url: str, model: str, prompts: list[str], max_tokens: int, temp: int | float, seeds: list[int], thinking: bool = False, timeout: int = 3600):
    n = len(prompts)
    if n == 1:
        r = post(url, model, prompts[0], max_tokens, temp, seeds[0], thinking=thinking, timeout=timeout)
        return r["tps"], r["ct"], r["dt"], r["sha"]
    with ThreadPoolExecutor(n) as ex:
        t0 = time.perf_counter()
        fs = [ex.submit(post, url, model, prompts[i], max_tokens, temp, seeds[i], thinking, True, timeout) for i in range(n)]
        res = [f.result() for f in fs]
        wall = time.perf_counter() - t0
    ct = sum(r["ct"] for r in res)
    return ct / wall, ct, wall, res[0]["sha"]


def make_prose(target_tokens: int, salt: str) -> str:
    unit = "Telemetry frame records thermal flux across turbine blade sections at nominal pressure. "
    n_rep = max(10, int(target_tokens / 14.0))
    return f"SALT_{salt}: " + (unit * n_rep) + "\nReply with the single word OK."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8881")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--label", default="RUN")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--prefill-sizes", default="16384,32768,65536,131072")
    ap.add_argument("--only-decode", action="store_true")
    ap.add_argument("--only-prefill", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--output-json", default="")
    args = ap.parse_args()

    post(args.url, args.model, "Say OK.", 16, 0.0, 1, timeout=args.timeout)

    res: dict = {"label": args.label}
    if not args.only_prefill:
        c1s, c2s, c3s, s1s, s2s, shas = [], [], [], [], [], []
        for _ in range(args.reps):
            v, _, _, sha = run_batch(args.url, args.model, PROMPTS_CODE[:1], args.tokens, 0.0, [201], timeout=args.timeout)
            c1s.append(v)
            shas.append(sha)
            v, _, _, _ = run_batch(args.url, args.model, PROMPTS_CODE[:2], args.tokens, 0.0, [201, 202], timeout=args.timeout)
            c2s.append(v)
            v, _, _, _ = run_batch(args.url, args.model, PROMPTS_CODE[:3], args.tokens, 0.0, [201, 202, 203], timeout=args.timeout)
            c3s.append(v)
            v, _, _, _ = run_batch(args.url, args.model, PROMPTS_SAMPLED[:1], args.tokens, 0.7, [301], timeout=args.timeout)
            s1s.append(v)
            v, _, _, _ = run_batch(args.url, args.model, PROMPTS_SAMPLED[:2], args.tokens, 0.7, [301, 302], timeout=args.timeout)
            s2s.append(v)

        c1 = statistics.median(c1s)
        c2 = statistics.median(c2s)
        c3 = statistics.median(c3s)
        s1 = statistics.median(s1s)
        s2 = statistics.median(s2s)
        dec_geo = math.exp(sum(math.log(x) for x in [c1, c2, c3, s1, s2]) / 5.0)
        res.update(
            {
                "C1": round(c1, 2),
                "C2": round(c2, 2),
                "C3": round(c3, 2),
                "S1": round(s1, 2),
                "S2": round(s2, 2),
                "DEC_GEO": round(dec_geo, 2),
                "C1_SHA": shas[0],
                "C1_ALL_SHAS": shas,
            }
        )
        print(
            f"[{args.label}] DECODE (med/{args.reps}): C1={c1:.2f} C2={c2:.2f} C3={c3:.2f} | "
            f"S1={s1:.2f} S2={s2:.2f} | DEC_GEO={dec_geo:.2f} | C1_SHA={shas[0]}",
            flush=True,
        )

    if not args.skip_prefill and not args.only_decode:
        pf_sizes = [int(x.strip()) for x in args.prefill_sizes.split(",") if x.strip()]
        pf_res = {}
        for sz in pf_sizes:
            vals = []
            pts = []
            for rep in range(args.reps):
                pr = make_prose(sz, f"{args.label}_{sz}_{rep}_{time.time_ns()}")
                r = post(args.url, args.model, pr, 2, 0.0, 401, timeout=args.timeout)
                eff = max(1, r["pt"] - r["cached"])
                pf_s = r["tf"].get("prefill_seconds") or r["dt"]
                tps = eff / pf_s if pf_s > 0 else 0.0
                vals.append(tps)
                pts.append(r["pt"])
                print(
                    f"  [{args.label}] PF~{sz} rep{rep+1}: pt={r['pt']} cached={r['cached']} pf_s={pf_s:.2f}s -> {tps:.2f} tok/s",
                    flush=True,
                )
            med = statistics.median(vals)
            pf_res[str(sz)] = {"tok_s": round(med, 2), "prompt_tokens": pts[0], "runs_tok_s": [round(v, 2) for v in vals]}
        res["PREFILL"] = pf_res

    print("JSON_RESULT=" + json.dumps(res), flush=True)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
