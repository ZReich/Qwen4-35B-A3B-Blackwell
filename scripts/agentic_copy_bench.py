#!/usr/bin/env python3
"""Deterministic Agentic Code-Edit & JSON Tool-Call Copy Benchmark.

Self-contained 8-task suite (code_refactor, edit_file_json, write_file_json, diff_patch)
using /v1/chat/completions with thinking disabled and deterministic pinned seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
import urllib.request

SAMPLE_PY = '''#!/usr/bin/env python3
"""Minimal token-throughput client helper for benchmark requests."""
import json
import time
import urllib.request


def post_request(url, model, prompt, max_tokens, temp, seed):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "seed": seed,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read())
    dt = time.perf_counter() - t0
    usage = data.get("usage") or {}
    ct = usage.get("completion_tokens", 0)
    return {"ct": ct, "dt": dt, "tps": ct / dt if dt > 0 else 0.0}
'''

SAMPLE_ZIG = '''//! Lightweight speculative-copy cost estimator and ring-buffer reset helper.
const std = @import("std");

pub const Estimator = struct {
    ema_ms: f64 = 0.0,
    samples: usize = 0,
    silent_steps: usize = 0,

    pub fn init(seed_ms: f64) Estimator {
        return .{ .ema_ms = seed_ms };
    }

    pub fn deinit(self: *Estimator) void {
        self.* = undefined;
    }

    pub fn blend(self: *Estimator, ms: f64) void {
        if (!std.math.isFinite(ms)) return;
        const alpha = if (self.samples < 8) 0.25 else 0.10;
        self.ema_ms = (1.0 - alpha) * self.ema_ms + alpha * ms;
        self.samples += 1;
    }

    pub fn cost(self: *const Estimator, tokens: usize) f64 {
        return self.ema_ms * @as(f64, @floatFromInt(tokens));
    }
};
'''

REPO_CTX = (
    "Repository context (read-only reference):\n"
    "=== scripts/client_helper.py ===\n" + SAMPLE_PY + "\n"
    "=== src/estimator.zig ===\n" + SAMPLE_ZIG + "\n"
)


def build_tasks():
    return [
        (
            "code_refactor_py",
            "code_refactor",
            REPO_CTX
            + "Task: Refactor `scripts/client_helper.py` to add `timeout=300` as a parameter to "
            "`post_request()` and pass `timeout=timeout` to `urllib.request.urlopen`, preserving "
            "every other line verbatim. Output ONLY the complete updated Python file inside a ```python block.",
            768,
            101,
        ),
        (
            "code_refactor_zig",
            "code_refactor",
            REPO_CTX
            + "Task: Refactor `src/estimator.zig` to add `pub fn reset(self: *Estimator) void { "
            "self.ema_ms = 0.0; self.samples = 0; self.silent_steps = 0; }` right after `deinit`, "
            "preserving every other line verbatim. Output ONLY the complete updated Zig file inside a ```zig block.",
            768,
            102,
        ),
        (
            "edit_file_json_py",
            "edit_file_json",
            REPO_CTX
            + 'Task: Emit ONLY a single valid JSON object with keys `"tool"` (`"edit_file"`), '
            '`"path"` (`"scripts/client_helper.py"`), `"old_text"` (verbatim copy of `post_request` '
            'from above, JSON-escaped with `\\n` and `\\"`), and `"new_text"` (same function verbatim '
            'except adding `timeout=300` parameter and `"Accept": "application/json"` to headers). Raw JSON only.',
            768,
            201,
        ),
        (
            "edit_file_json_zig",
            "edit_file_json",
            REPO_CTX
            + 'Task: Emit ONLY a single valid JSON object with keys `"tool"` (`"edit_file"`), '
            '`"path"` (`"src/estimator.zig"`), `"old_text"` (verbatim copy of `blend` and `cost` '
            'from above, JSON-escaped with `\\n` and `\\"`), and `"new_text"` (same block verbatim '
            'except clamping `ms` with `@max(0.0, ms)` in `blend`). Raw JSON only.',
            768,
            202,
        ),
        (
            "write_file_json_py",
            "write_file_json",
            REPO_CTX
            + 'Task: Emit ONLY a single valid JSON object with keys `"tool"` (`"write_file"`), '
            '`"path"` (`"scripts/client_helper.py"`), and `"content"` containing the ENTIRE updated '
            'Python file above (JSON-escaped with `\\n` and `\\"`) adding `"User-Agent": "bench/1.0"` '
            "to headers in `post_request()`. Raw JSON only.",
            768,
            301,
        ),
        (
            "write_file_json_zig",
            "write_file_json",
            REPO_CTX
            + 'Task: Emit ONLY a single valid JSON object with keys `"tool"` (`"write_file"`), '
            '`"path"` (`"src/estimator.zig"`), and `"content"` containing the ENTIRE `estimator.zig` '
            'file above (JSON-escaped with `\\n` and `\\"`) clamping `ms` with `@max(0.0, ms)` in `blend`. Raw JSON only.',
            768,
            302,
        ),
        (
            "diff_patch_py",
            "diff_patch",
            REPO_CTX
            + "Task: Produce a unified diff (`--- a/scripts/client_helper.py` / `+++ b/scripts/client_helper.py`) "
            "with verbatim surrounding context adding `\"User-Agent\": \"bench/1.0\"` to `headers` in "
            "`post_request()` and `timeout=300` to `urlopen`. Output ONLY the unified diff.",
            640,
            401,
        ),
        (
            "diff_patch_zig",
            "diff_patch",
            REPO_CTX
            + "Task: Produce a unified diff (`--- a/src/estimator.zig` / `+++ b/src/estimator.zig`) "
            "with full verbatim surrounding context of `blend` and `cost`, clamping `ms` with `@max(0.0, ms)` "
            "in `blend`. Output ONLY the unified diff.",
            640,
            402,
        ),
    ]


def post_chat(url: str, model: str, prompt: str, max_tokens: int, seed: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
        "draft": True,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        d = json.loads(resp.read())
    dt = time.perf_counter() - t0
    u = d.get("usage") or {}
    pt = u.get("prompt_tokens", 0)
    ct = u.get("completion_tokens", 0)
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    txt = (d["choices"][0]["message"].get("content") or "")
    sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:12]
    return {
        "pt": pt,
        "ct": ct,
        "cached": cached,
        "dt": dt,
        "tps": ct / dt if dt > 0 else 0.0,
        "sha": sha,
        "clen": len(txt),
        "esc_nl": txt.count("\\n"),
        "esc_qt": txt.count('\\"'),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8881")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--label", default="M2-BASE-SM120")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--output-json", default="")
    args = ap.parse_args()

    tasks = build_tasks()
    _ = post_chat(args.url, args.model, "Reply OK.", 8, 1)

    results = {}
    cat_tps: dict[str, list[float]] = {}
    total_ct = 0
    total_dt = 0.0
    print(f"=== AGENTIC COPY BENCH [{args.label}] ({len(tasks)} tasks, reps={args.reps}, warm={args.warm}) ===", flush=True)
    for name, cat, prompt, max_tok, seed in tasks:
        if args.warm:
            _ = post_chat(args.url, args.model, prompt, 2, seed)
        runs = [post_chat(args.url, args.model, prompt, max_tok, seed) for _ in range(args.reps)]
        med_tps = statistics.median(x["tps"] for x in runs)
        med_dt = statistics.median(x["dt"] for x in runs)
        r0 = runs[0]
        total_ct += r0["ct"]
        total_dt += med_dt
        results[name] = {
            "cat": cat,
            "pt": r0["pt"],
            "ct": r0["ct"],
            "cached": r0["cached"],
            "dt": round(med_dt, 3),
            "tps": round(med_tps, 1),
            "sha": r0["sha"],
            "clen": r0["clen"],
            "esc_nl": r0["esc_nl"],
            "esc_qt": r0["esc_qt"],
        }
        cat_tps.setdefault(cat, []).append(med_tps)
        etag = f" \\n={r0['esc_nl']} \\\"={r0['esc_qt']}" if "json" in cat else ""
        print(f"  {name:20s} | pt={r0['pt']:4d} ct={r0['ct']:3d} clen={r0['clen']:4d} | {med_dt:5.2f}s | {med_tps:6.1f} tok/s | sha={r0['sha']}{etag}", flush=True)

    cat_summary = {c: round(math.prod(v) ** (1.0 / len(v)), 1) for c, v in cat_tps.items()}
    all_tps = [v["tps"] for v in results.values()]
    geo_all = round(math.prod(all_tps) ** (1.0 / len(all_tps)), 1)
    json_tps = [v["tps"] for v in results.values() if "json" in v["cat"]]
    geo_json = round(math.prod(json_tps) ** (1.0 / len(json_tps)), 1)
    raw_tps = [v["tps"] for v in results.values() if "json" not in v["cat"]]
    geo_raw = round(math.prod(raw_tps) ** (1.0 / len(raw_tps)), 1)
    agg_tps = round(total_ct / total_dt, 1) if total_dt > 0 else 0.0

    summary = {
        "label": args.label,
        "geo_all": geo_all,
        "geo_raw": geo_raw,
        "geo_json": geo_json,
        "agg_tps": agg_tps,
        "total_ct": total_ct,
        "total_dt": round(total_dt, 2),
        "cats": cat_summary,
        "tasks": results,
    }
    print(f"SUMMARY [{args.label}]: GEO_ALL={geo_all} | GEO_RAW={geo_raw} | GEO_JSON={geo_json} | AGG={agg_tps} tok/s ({total_ct} tok in {total_dt:.2f}s)", flush=True)
    print(f"  CATS: {json.dumps(cat_summary)}", flush=True)
    print("JSON_RESULT=" + json.dumps(summary), flush=True)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
