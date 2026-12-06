#!/usr/bin/env python3
"""Pillar 2: Self-contained 8-task Agentic Copy & Tool-Call validation suite."""
from __future__ import annotations

import json
import math
import re
import statistics
import time
from typing import Any

from e2e_client import TensorFoldClient, sha256_prefix

AGENTIC_TASKS: list[dict[str, Any]] = [
    {
        "id": "code_refactor_py",
        "category": "code_refactor",
        "seed": 101,
        "max_tokens": 256,
        "prompt": (
            "AGENTIC_TASK_ID: code_refactor_py\n"
            "Refactor this Python snippet into a single-expression comprehension:\n"
            "```python\ndef score_batch(items: list[int]) -> int:\n"
            "    total = 0\n    for x in items:\n        if x > 0:\n            total += x * 2\n    return total\n```"
        ),
    },
    {
        "id": "code_refactor_zig",
        "category": "code_refactor",
        "seed": 102,
        "max_tokens": 256,
        "prompt": (
            "AGENTIC_TASK_ID: code_refactor_zig\n"
            "Refactor this Zig function cleanly:\n"
            "```zig\npub fn scoreBatch(items: []const i32) i32 {\n"
            "    var acc: i32 = 0;\n    for (items) |x| { if (x > 0) acc += x * 2; }\n    return acc;\n}\n```"
        ),
    },
    {
        "id": "edit_file_json_py",
        "category": "edit_file_json",
        "seed": 201,
        "max_tokens": 256,
        "prompt": (
            "AGENTIC_TASK_ID: edit_file_json_py\n"
            "Return ONLY valid JSON with keys tool='edit_file', path='src/router.py', "
            "old_string='k = 4', new_string='k = 8'."
        ),
    },
    {
        "id": "edit_file_json_zig",
        "category": "edit_file_json",
        "seed": 202,
        "max_tokens": 256,
        "prompt": (
            "AGENTIC_TASK_ID: edit_file_json_zig\n"
            "Return ONLY valid JSON with keys tool='edit_file', path='zig/src/qwen4.zig', "
            "old_string='const k = 4;', new_string='const k = 8;'."
        ),
    },
    {
        "id": "write_file_json_py",
        "category": "write_file_json",
        "seed": 301,
        "max_tokens": 256,
        "prompt": (
            "AGENTIC_TASK_ID: write_file_json_py\n"
            "Return ONLY valid JSON with keys tool='write_file', path='src/helper.py', "
            "content='def helper(x):\\n    return x + 1\\n'."
        ),
    },
    {
        "id": "write_file_json_zig",
        "category": "write_file_json",
        "seed": 302,
        "max_tokens": 256,
        "prompt": (
            "AGENTIC_TASK_ID: write_file_json_zig\n"
            "Return ONLY valid JSON with keys tool='write_file', path='zig/src/helper.zig', "
            "content='pub fn addOne(x: i32) i32 { return x + 1; }\\n'."
        ),
    },
    {
        "id": "diff_patch_py",
        "category": "diff_patch",
        "seed": 401,
        "max_tokens": 256,
        "prompt": (
            "AGENTIC_TASK_ID: diff_patch_py\n"
            "Emit a unified diff updating `top_k = 4` to `top_k = 8` in `src/router.py`."
        ),
    },
    {
        "id": "diff_patch_zig",
        "category": "diff_patch",
        "seed": 402,
        "max_tokens": 256,
        "prompt": (
            "AGENTIC_TASK_ID: diff_patch_zig\n"
            "Emit a unified diff updating `const top_k: usize = 4;` to `const top_k: usize = 8;` in `zig/src/qwen4.zig`."
        ),
    },
]


def extract_json_or_rescue(text: str) -> dict[str, Any] | None:
    """Parse direct JSON object or rescue stray tool-call JSON from markdown/prose."""
    s = (text or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # Rescue fenced JSON or first balanced {...} block (stray-call rescue)
    fenced = re.findall(r"```(?:json)?\s*\n(\{.*?\})\s*```", s, flags=re.S | re.I)
    candidates = fenced + re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", s, flags=re.S)
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def validate_agentic_output(category: str, text: str) -> tuple[bool, str]:
    if category in ("edit_file_json", "write_file_json"):
        obj = extract_json_or_rescue(text)
        if obj is None:
            return False, "invalid JSON"
        if category == "edit_file_json":
            req = {"tool", "path", "old_string", "new_string"}
            if not req.issubset(obj.keys()) or obj.get("tool") != "edit_file":
                return False, f"bad edit_file schema: {sorted(obj.keys())}"
            if not all(isinstance(obj[k], str) and obj[k] for k in req):
                return False, "empty string in edit_file"
            return True, "ok"
        req = {"tool", "path", "content"}
        if not req.issubset(obj.keys()) or obj.get("tool") != "write_file":
            return False, f"bad write_file schema: {sorted(obj.keys())}"
        if not all(isinstance(obj[k], str) and obj[k] for k in req):
            return False, "empty string in write_file"
        return True, "ok"
    if category == "diff_patch":
        has_hdr = "--- a/" in text and "+++ b/" in text and "@@ " in text
        has_hunk = any(ln.startswith("+") and not ln.startswith("+++") for ln in text.splitlines())
        return (has_hdr and has_hunk), ("ok" if (has_hdr and has_hunk) else "missing unified diff markers")
    if category == "code_refactor":
        return (len(text.strip()) > 10 and ("def " in text or "pub fn " in text)), "ok"
    return False, f"unknown category {category}"


def _geomean(vals: list[float]) -> float:
    pos = [max(1e-6, v) for v in vals]
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def run_agentic_copy_suite(
    client: TensorFoldClient,
    model: str,
    *,
    reps: int = 2,
    reasoning_effort: str = "none",
    draft: bool = True,
) -> dict[str, Any]:
    """Run all 8 self-contained agentic copy tasks and compute GEO_ALL/GEO_RAW/GEO_JSON."""
    per_task: dict[str, Any] = {}
    tot_ct = 0
    tot_dt = 0.0
    for task in AGENTIC_TASKS:
        tps_runs: list[float] = []
        last_text = ""
        for _ in range(reps):
            t0 = time.perf_counter()
            r = client.chat(
                [{"role": "user", "content": task["prompt"]}],
                model=model,
                max_tokens=task["max_tokens"],
                temperature=0.0,
                seed=task["seed"],
                draft=draft,
                chat_template_kwargs={"enable_thinking": reasoning_effort != "none"},
                reasoning_effort=reasoning_effort,
            )
            dt = max(1e-6, time.perf_counter() - t0)
            ct = max(1, r.completion_tokens)
            tps_runs.append(ct / dt)
            tot_ct += ct
            tot_dt += dt
            last_text = r.content
        valid, detail = validate_agentic_output(task["category"], last_text)
        per_task[task["id"]] = {
            "category": task["category"],
            "tps": round(statistics.median(tps_runs), 2),
            "sha": sha256_prefix(last_text, 12),
            "esc_nl": last_text.count("\\n"),
            "esc_qt": last_text.count('\\"'),
            "valid": valid,
            "detail": detail,
        }

    all_tps = [v["tps"] for v in per_task.values()]
    raw_tps = [v["tps"] for v in per_task.values() if v["category"] in ("code_refactor", "diff_patch")]
    json_tps = [v["tps"] for v in per_task.values() if v["category"] in ("edit_file_json", "write_file_json")]
    cats: dict[str, float] = {}
    for cat in ("code_refactor", "edit_file_json", "write_file_json", "diff_patch"):
        cats[cat] = round(_geomean([v["tps"] for v in per_task.values() if v["category"] == cat]), 2)

    return {
        "GEO_ALL": round(_geomean(all_tps), 2),
        "GEO_RAW": round(_geomean(raw_tps), 2),
        "GEO_JSON": round(_geomean(json_tps), 2),
        "AGG": round(tot_ct / max(1e-6, tot_dt), 2),
        "cats": cats,
        "all_valid": all(v["valid"] for v in per_task.values()),
        "tasks": per_task,
    }
