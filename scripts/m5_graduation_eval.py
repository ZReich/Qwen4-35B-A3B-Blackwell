#!/usr/bin/env python3
"""M5 Final Intelligence Certification (SKILL.md Section 7) & Paired McNemar Grader."""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from scipy.stats import binomtest as _scipy_binomtest
except ImportError:
    _scipy_binomtest = None

try:
    import jsonschema as _jsonschema
except ImportError:
    _jsonschema = None


ALL_BENCHMARKS = (
    "aime24",
    "aime25",
    "gpqa",
    "lcb60",
    "lcb_full",
    "humaneval_plus",
    "bfcl120",
    "json40",
    "diff40",
    "needle256k",
)

DEFAULT_BENCHMARKS = (
    "aime24",
    "aime25",
    "gpqa",
    "lcb60",
    "humaneval_plus",
    "bfcl120",
    "json40",
    "diff40",
    "needle256k",
)


def exact_mcnemar_p(n_10: int, n_01: int) -> float:
    """Two-sided exact McNemar binomial p-value."""
    if n_10 < 0 or n_01 < 0:
        raise ValueError(f"Discordant counts must be >= 0: n_10={n_10}, n_01={n_01}")
    n = n_10 + n_01
    if n == 0:
        return 1.0
    k = min(n_10, n_01)
    if _scipy_binomtest is not None:
        return round(float(_scipy_binomtest(k, n, 0.5, alternative="two-sided").pvalue), 6)
    log_half_n = -n * math.log(2.0)
    lgamma_n1 = math.lgamma(n + 1)
    log_terms = [
        lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(k + 1)
    ]
    max_lt = max(log_terms)
    tot = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return min(1.0, round(2.0 * tot, 6))


def _http_get_json(url: str, timeout: int = 30, api_key: str = "") -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    timeout: int = 300,
    api_key: str = "",
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def discover_model(base_url: str, api_key: str = "", timeout: int = 30) -> str:
    data = _http_get_json(base_url.rstrip("/") + "/v1/models", timeout=timeout, api_key=api_key)
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models returned from {base_url}/v1/models")
    return str(models[0]["id"])


def chat_complete(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 1234,
    enable_thinking: bool = False,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    response_format: dict[str, Any] | None = None,
    timeout: int = 300,
    api_key: str = "",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if response_format is not None:
        body["response_format"] = response_format
    resp = _http_post_json(
        base_url.rstrip("/") + "/v1/chat/completions",
        body,
        timeout=timeout,
        api_key=api_key,
    )
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = resp.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    finish_reason = str(ch.get("finish_reason") or "")
    hit_cap = finish_reason == "length" or (max_tokens > 0 and comp_toks >= max_tokens)
    return {
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": finish_reason,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": comp_toks,
        "hit_cap": hit_cap,
    }


def extract_last_boxed(text: str) -> str | None:
    """Extract content of last \\boxed{...} supporting nested braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    chars: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            chars.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                chars.append(ch)
        else:
            chars.append(ch)
        i += 1
    if depth != 0:
        return None
    return "".join(chars).strip()


def normalize_aime_int(raw: str | None) -> int | None:
    if not raw:
        return None
    s = raw.strip().replace(",", "").replace("$", "").strip()
    m = re.fullmatch(r"[-+]?\d+", s)
    if not m:
        m = re.search(r"[-+]?\d+", s)
        if not m:
            return None
        s = m.group(0)
    try:
        return int(s)
    except ValueError:
        return None


def grade_aime_response(content: str, gold: str) -> tuple[bool, dict[str, Any]]:
    boxed = extract_last_boxed(content)
    pred_i = normalize_aime_int(boxed)
    gold_i = normalize_aime_int(gold)
    ok = boxed is not None and pred_i is not None and gold_i is not None and pred_i == gold_i
    return ok, {"boxed": boxed, "pred": pred_i, "gold": gold_i}


def extract_mc_letter(content: str) -> str | None:
    boxed = extract_last_boxed(content)
    if boxed:
        m = re.search(r"\b([A-D])\b", boxed.upper())
        if m:
            return m.group(1)
        if boxed.strip().upper() in ("A", "B", "C", "D"):
            return boxed.strip().upper()
    for pat in (
        r"(?:Answer|FINAL|Choice)\s*[:=]\s*\(?([A-D])\)?\b",
        r"\b([A-D])\s*$",
    ):
        matches = re.findall(pat, content.strip(), re.I)
        if matches:
            return matches[-1].upper()
    return None


def grade_gpqa_response(content: str, gold_letter: str) -> tuple[bool, dict[str, Any]]:
    pred = extract_mc_letter(content)
    ok = pred is not None and pred == gold_letter.strip().upper()
    return ok, {"pred": pred, "gold": gold_letter.strip().upper()}


def extract_python_code(content: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", content, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return content.strip()


def extract_diff_block(content: str) -> str:
    blocks = re.findall(r"```(?:diff|patch)?\s*\n(.*?)```", content, re.S | re.I)
    if blocks:
        txt = blocks[-1].strip()
    else:
        txt = content.strip()
    return txt + ("\n" if txt and not txt.endswith("\n") else "")


def extract_json_payload(content: str) -> Any:
    raw = content.strip()
    fence = re.findall(r"```(?:json)?\s*\n(.*?)```", raw, re.S | re.I)
    if fence:
        raw = fence[-1].strip()
    return json.loads(raw)


def _fallback_validate_schema(instance: Any, schema: dict[str, Any]) -> None:
    stype = schema.get("type")
    if stype == "object":
        if not isinstance(instance, dict):
            raise ValueError(f"Expected object, got {type(instance).__name__}")
        for req in schema.get("required", []):
            if req not in instance:
                raise ValueError(f"Missing required property {req!r}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = set(instance) - set(props)
            if extra:
                raise ValueError(f"Unexpected properties: {sorted(extra)}")
        for k, v in instance.items():
            if k in props:
                _fallback_validate_schema(v, props[k])
    elif stype == "array":
        if not isinstance(instance, list):
            raise ValueError(f"Expected array, got {type(instance).__name__}")
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise ValueError("Array shorter than minItems")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise ValueError("Array longer than maxItems")
        if "items" in schema:
            for el in instance:
                _fallback_validate_schema(el, schema["items"])
    elif stype == "string":
        if not isinstance(instance, str):
            raise ValueError(f"Expected string, got {type(instance).__name__}")
    elif stype == "integer":
        if isinstance(instance, bool) or not isinstance(instance, int):
            raise ValueError(f"Expected integer, got {type(instance).__name__}")
    elif stype == "number":
        if isinstance(instance, bool) or not isinstance(instance, (int, float)):
            raise ValueError(f"Expected number, got {type(instance).__name__}")
    elif stype == "boolean":
        if not isinstance(instance, bool):
            raise ValueError(f"Expected boolean, got {type(instance).__name__}")
    if "enum" in schema and instance not in schema["enum"]:
        raise ValueError(f"Value {instance!r} not in enum {schema['enum']!r}")


def grade_json40_response(content: str, schema: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    try:
        obj = extract_json_payload(content)
        if _jsonschema is not None:
            _jsonschema.validate(instance=obj, schema=schema)
        else:
            _fallback_validate_schema(obj, schema)
        return True, {"parsed": True}
    except Exception as exc:
        return False, {"parsed": False, "error": str(exc)[:200]}


def grade_diff40_response(
    content: str,
    base_files: dict[str, str],
    check_assertions: list[dict[str, str]] | None = None,
) -> tuple[bool, dict[str, Any]]:
    diff_txt = extract_diff_block(content)
    if not diff_txt.strip():
        return False, {"error": "empty diff"}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for rel, body in base_files.items():
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(body.encode("utf-8"))
        patch_file = root / "_cand.patch"
        patch_file.write_bytes(diff_txt.encode("utf-8"))
        chk = subprocess.run(
            ["git", "apply", "--check", str(patch_file)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if chk.returncode != 0:
            return False, {"git_apply_check": False, "stderr": chk.stderr.strip()[:240]}
        app = subprocess.run(
            ["git", "apply", str(patch_file)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if app.returncode != 0:
            return False, {"git_apply": False, "stderr": app.stderr.strip()[:240]}
        for chk_item in check_assertions or []:
            rel = chk_item["file"]
            fp = root / rel
            if not fp.is_file():
                return False, {"assertion": f"missing file {rel}"}
            new_txt = fp.read_text(encoding="utf-8", errors="replace")
            if "contains" in chk_item and chk_item["contains"] not in new_txt:
                return False, {"assertion": f"missing substring {chk_item['contains']!r}"}
            if "not_contains" in chk_item and chk_item["not_contains"] in new_txt:
                return False, {"assertion": f"forbidden substring {chk_item['not_contains']!r}"}
    return True, {"git_apply_check": True}


def _normalize_stdout(s: str) -> list[str]:
    return [line.rstrip() for line in s.strip().splitlines()]


def grade_lcb_solution(
    code: str,
    item: dict[str, Any],
    timeout_s: float = 5.0,
) -> tuple[bool, dict[str, Any]]:
    cases = list(item.get("public_test_cases") or []) + list(item.get("private_test_cases") or [])
    if not cases:
        return False, {"error": "no test cases"}
    fn_name = (item.get("metadata") or {}).get("func_name")
    with tempfile.TemporaryDirectory() as td:
        sol_path = Path(td) / "solution.py"
        sol_path.write_text(code, encoding="utf-8")
        passed = 0
        for idx, tc in enumerate(cases):
            ttype = tc.get("testtype") or ("functional" if fn_name else "stdin")
            if ttype == "functional" and fn_name:
                harness = (
                    "import json, sys\n"
                    "import solution\n"
                    "args = [json.loads(line) for line in sys.stdin.read().splitlines() if line.strip()]\n"
                    f"fn = getattr(solution, {fn_name!r}, None)\n"
                    "if fn is None and hasattr(solution, 'Solution'):\n"
                    f"    fn = getattr(solution.Solution(), {fn_name!r})\n"
                    "res = fn(*args)\n"
                    "print(json.dumps(res))\n"
                )
                cmd = [sys.executable, "-c", harness]
            else:
                cmd = [sys.executable, str(sol_path)]
            try:
                proc = subprocess.run(
                    cmd,
                    input=str(tc["input"]),
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, {"passed": passed, "total": len(cases), "failed_at": idx, "reason": "timeout"}
            if proc.returncode != 0:
                return False, {
                    "passed": passed,
                    "total": len(cases),
                    "failed_at": idx,
                    "reason": "runtime_error",
                    "stderr": proc.stderr.strip()[:200],
                }
            if ttype == "functional" and fn_name:
                try:
                    got = json.loads(proc.stdout.strip())
                    exp = json.loads(str(tc["output"]).strip())
                    ok_case = got == exp
                except Exception:
                    ok_case = _normalize_stdout(proc.stdout) == _normalize_stdout(str(tc["output"]))
            else:
                ok_case = _normalize_stdout(proc.stdout) == _normalize_stdout(str(tc["output"]))
            if not ok_case:
                return False, {"passed": passed, "total": len(cases), "failed_at": idx, "reason": "wrong_answer"}
            passed += 1
    return True, {"passed": passed, "total": len(cases)}


def grade_humaneval_plus_solution(
    code: str,
    item: dict[str, Any],
    timeout_s: float = 8.0,
) -> tuple[bool, dict[str, Any]]:
    entry = item["entry_point"]
    prompt = item["prompt"]
    full_code = code if re.search(rf"\bdef\s+{re.escape(entry)}\b", code) else f"{prompt}\n{code}"
    ref_code = f"{prompt}\n{item['canonical_solution']}"
    contract = item.get("contract") or ""
    inputs = list(item.get("base_input") or []) + list(item.get("plus_input") or [])
    atol = float(item.get("atol") or 1e-6)
    if not inputs:
        return False, {"error": "no inputs"}

    driver = (
        "import copy, json, math, sys\n"
        "data = json.loads(sys.stdin.read())\n"
        "ns_ref, ns_cand = {}, {}\n"
        "exec(compile(data['ref'], '<ref>', 'exec'), ns_ref)\n"
        "exec(compile(data['cand'], '<cand>', 'exec'), ns_cand)\n"
        "fn_ref = ns_ref[data['entry']]\n"
        "fn_cand = ns_cand[data['entry']]\n"
        "atol = data['atol']\n"
        "def eq(a, b):\n"
        "    if isinstance(a, float) or isinstance(b, float):\n"
        "        try:\n"
        "            return abs(float(a) - float(b)) <= atol\n"
        "        except Exception:\n"
        "            return False\n"
        "    if type(a) is not type(b):\n"
        "        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):\n"
        "            return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))\n"
        "        return a == b\n"
        "    if isinstance(a, (list, tuple)):\n"
        "        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))\n"
        "    if isinstance(a, dict):\n"
        "        return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)\n"
        "    return a == b\n"
        "for idx, args in enumerate(data['inputs']):\n"
        "    exp = fn_ref(*copy.deepcopy(args))\n"
        "    got = fn_cand(*copy.deepcopy(args))\n"
        "    if not eq(got, exp):\n"
        "        print(json.dumps({'ok': False, 'failed_at': idx, 'total': len(data['inputs'])}))\n"
        "        sys.exit(0)\n"
        "print(json.dumps({'ok': True, 'passed': len(data['inputs']), 'total': len(data['inputs'])}))\n"
    )
    payload = {
        "ref": ref_code,
        "cand": full_code,
        "entry": entry,
        "inputs": inputs,
        "atol": atol,
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-c", driver],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, {"reason": "timeout", "total": len(inputs)}
    if proc.returncode != 0:
        return False, {"reason": "runtime_error", "stderr": proc.stderr.strip()[:200]}
    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        return bool(res.get("ok")), res
    except Exception as exc:
        return False, {"reason": "bad_driver_output", "error": str(exc)}


def _parse_tool_calls_from_response(resp: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    for tc in resp.get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        args_raw = fn.get("arguments", {})
        if isinstance(args_raw, str):
            try:
                args = json.loads(args_raw)
            except Exception:
                args = {}
        elif isinstance(args_raw, dict):
            args = args_raw
        else:
            args = {}
        if name:
            calls.append((name, args))
    if calls:
        return calls
    # Fallback: parse <tool_call>{...}</tool_call> or <function=...> XML in content
    txt = str(resp.get("content") or "")
    for m in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", txt, re.S):
        try:
            obj = json.loads(m)
            if "name" in obj:
                calls.append((str(obj["name"]), dict(obj.get("arguments") or {})))
        except Exception:
            pass
    if calls:
        return calls
    for fn_name, fn_body in re.findall(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", txt, re.S):
        args: dict[str, Any] = {}
        for pname, pval_raw in re.findall(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", fn_body, re.S):
            pval_s = pval_raw.strip()
            try:
                args[pname] = json.loads(pval_s)
            except Exception:
                args[pname] = pval_s
        calls.append((fn_name.strip(), args))
    return calls


def _bfcl_val_matches(pred_val: Any, allowed: list[Any]) -> bool:
    for exp in allowed:
        if exp == "":
            return True
        if isinstance(exp, bool) and isinstance(pred_val, bool):
            if pred_val == exp:
                return True
        elif isinstance(exp, (int, float)) and not isinstance(exp, bool):
            if isinstance(pred_val, (int, float)) and not isinstance(pred_val, bool):
                if abs(float(pred_val) - float(exp)) <= 1e-6:
                    return True
        elif isinstance(exp, str) and isinstance(pred_val, str):
            if pred_val.strip().lower() == exp.strip().lower():
                return True
        elif isinstance(exp, dict) and isinstance(pred_val, dict):
            all_ok = True
            for dk, d_allowed in exp.items():
                if isinstance(d_allowed, list):
                    if dk not in pred_val:
                        if "" in d_allowed:
                            continue
                        all_ok = False
                        break
                    if not _bfcl_val_matches(pred_val[dk], d_allowed):
                        all_ok = False
                        break
                else:
                    if dk not in pred_val or not _bfcl_val_matches(pred_val[dk], [d_allowed]):
                        all_ok = False
                        break
            if all_ok:
                return True
        elif isinstance(exp, list) and isinstance(pred_val, list):
            if len(exp) == len(pred_val) and all(_bfcl_val_matches(pv, [ev]) for pv, ev in zip(pred_val, exp)):
                return True
        elif pred_val == exp:
            return True
    return False


def _match_single_call(
    pred_name: str,
    pred_args: dict[str, Any],
    gt_entry: dict[str, Any],
    func_schemas: dict[str, dict[str, Any]],
) -> bool:
    if len(gt_entry) != 1:
        return False
    gt_name, gt_params = next(iter(gt_entry.items()))
    # BFCL replaces dots with underscores in OpenAI tool schemas sometimes
    if pred_name != gt_name and pred_name != gt_name.replace(".", "_"):
        return False
    schema = func_schemas.get(pred_name) or func_schemas.get(gt_name) or {}
    req_fields = set(((schema.get("parameters") or {}).get("required")) or [])
    for k, allowed in gt_params.items():
        if k not in pred_args:
            if "" in allowed or k not in req_fields:
                continue
            return False
        if not _bfcl_val_matches(pred_args[k], allowed):
            return False
    return True


def grade_bfcl_response(resp: dict[str, Any], item: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    calls = _parse_tool_calls_from_response(resp)
    if item.get("is_irrelevance"):
        ok = len(calls) == 0
        return ok, {"calls": len(calls), "expected": 0}
    gt_list = list(item.get("ground_truth") or [])
    if len(calls) != len(gt_list):
        return False, {"calls": len(calls), "expected": len(gt_list)}
    func_schemas: dict[str, dict[str, Any]] = {}
    for fn_def in item.get("function") or []:
        n = str(fn_def.get("name") or "")
        func_schemas[n] = fn_def
        func_schemas[n.replace(".", "_")] = fn_def
    unmatched = list(gt_list)
    for cname, cargs in calls:
        hit = -1
        for i, gt_entry in enumerate(unmatched):
            if _match_single_call(cname, cargs, gt_entry, func_schemas):
                hit = i
                break
        if hit < 0:
            return False, {"mismatch_call": cname, "calls": len(calls)}
        unmatched.pop(hit)
    return True, {"calls": len(calls)}


def _normalize_bfcl_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [_normalize_bfcl_schema(el) for el in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k == "type":
            if v == "float":
                out[k] = "number"
            elif v == "dict":
                out[k] = "object"
            elif v == "tuple":
                out[k] = "array"
            elif v == "any":
                continue
            else:
                out[k] = v
        elif k == "properties" and isinstance(v, dict):
            out[k] = {pk: _normalize_bfcl_schema(pv) for pk, pv in v.items()}
        elif k in ("items", "additionalProperties") and isinstance(v, (dict, list)):
            out[k] = _normalize_bfcl_schema(v)
        elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
            out[k] = [_normalize_bfcl_schema(el) for el in v]
        else:
            out[k] = v
    return out


def _bfcl_openai_tools(funcs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools = []
    for f in funcs:
        raw_params = dict(f.get("parameters") or {"type": "object", "properties": {}})
        params = _normalize_bfcl_schema(raw_params)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": str(f["name"]).replace(".", "_"),
                    "description": str(f.get("description") or ""),
                    "parameters": params,
                },
            }
        )
    return tools


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run_benchmark(
    bench: str,
    base_url: str,
    model: str,
    datasets_dir: Path,
    probes_dir: Path | None,
    *,
    temp: float,
    seed: int,
    max_tokens: int,
    enable_thinking: bool,
    timeout: int,
    api_key: str,
) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    if bench in ("aime24", "aime25"):
        items = _load_jsonl(datasets_dir / f"{bench}.jsonl")
        for it in items:
            prompt = (
                f"{it['problem']}\n\n"
                "Solve carefully and put ONLY the final integer answer inside \\boxed{}."
            )
            resp = chat_complete(
                base_url, model, [{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=temp, seed=seed,
                enable_thinking=enable_thinking, timeout=timeout, api_key=api_key,
            )
            ok, meta = grade_aime_response(resp["content"], str(it["answer"]))
            details.append({"id": it["id"], "ok": ok, "hit_cap": resp["hit_cap"], "completion_tokens": resp["completion_tokens"], **meta})

    elif bench == "gpqa":
        items = _load_jsonl(datasets_dir / "gpqa_diamond.jsonl")
        for it in items:
            ch = it["choices"]
            prompt = (
                f"{it['question']}\n\n"
                f"A) {ch['A']}\nB) {ch['B']}\nC) {ch['C']}\nD) {ch['D']}\n\n"
                "Reply with ONLY the single correct option letter (A, B, C, or D) inside \\boxed{}."
            )
            resp = chat_complete(
                base_url, model, [{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=temp, seed=seed,
                enable_thinking=enable_thinking, timeout=timeout, api_key=api_key,
            )
            ok, meta = grade_gpqa_response(resp["content"], it["gold_letter"])
            details.append({"id": it["id"], "ok": ok, "hit_cap": resp["hit_cap"], "completion_tokens": resp["completion_tokens"], **meta})

    elif bench in ("lcb60", "lcb_full"):
        fn = "lcb_v6_stratified60.jsonl" if bench == "lcb60" else "lcb_v6_full.jsonl"
        items = _load_jsonl(datasets_dir / fn)
        for it in items:
            starter = it.get("starter_code") or ""
            starter_note = f"\nStarter code:\n```python\n{starter}\n```" if starter.strip() else ""
            prompt = (
                f"Solve the following programming problem in Python 3.\n"
                f"Title: {it.get('question_title', '')}\n\n{it['question_content']}{starter_note}\n\n"
                "Put the complete runnable Python solution inside a single ```python``` block."
            )
            resp = chat_complete(
                base_url, model, [{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=temp, seed=seed,
                enable_thinking=enable_thinking, timeout=timeout, api_key=api_key,
            )
            code = extract_python_code(resp["content"])
            ok, meta = grade_lcb_solution(code, it)
            details.append({"id": it["id"], "ok": ok, "hit_cap": resp["hit_cap"], "completion_tokens": resp["completion_tokens"], **meta})

    elif bench == "humaneval_plus":
        items = _load_jsonl(datasets_dir / "humaneval_plus.jsonl")
        for it in items:
            prompt = (
                f"Complete the following Python function `{it['entry_point']}`.\n"
                f"```python\n{it['prompt']}\n```\n"
                "Return the complete Python function inside a ```python``` block."
            )
            resp = chat_complete(
                base_url, model, [{"role": "user", "content": prompt}],
                max_tokens=min(max_tokens, 2048), temperature=temp, seed=seed,
                enable_thinking=enable_thinking, timeout=timeout, api_key=api_key,
            )
            code = extract_python_code(resp["content"])
            ok, meta = grade_humaneval_plus_solution(code, it)
            details.append({"id": it["id"], "ok": ok, "hit_cap": resp["hit_cap"], "completion_tokens": resp["completion_tokens"], **meta})

    elif bench == "bfcl120":
        items = _load_jsonl(datasets_dir / "bfcl_120.jsonl")
        for it in items:
            q_turns = it.get("question") or []
            msgs = q_turns[0] if q_turns and isinstance(q_turns[0], list) else [{"role": "user", "content": str(q_turns)}]
            tools = _bfcl_openai_tools(it.get("function") or [])
            resp = chat_complete(
                base_url, model, msgs,
                max_tokens=min(max_tokens, 1024), temperature=temp, seed=seed,
                enable_thinking=enable_thinking, tools=tools or None,
                tool_choice="auto" if tools else None, timeout=timeout, api_key=api_key,
            )
            ok, meta = grade_bfcl_response(resp, it)
            details.append({"id": it["id"], "ok": ok, "hit_cap": resp["hit_cap"], "completion_tokens": resp["completion_tokens"], **meta})

    elif bench == "json40":
        items = _load_jsonl(datasets_dir / "json_40.jsonl")
        for it in items:
            rf = {"type": "json_schema", "json_schema": {"name": it["id"], "strict": True, "schema": it["schema"]}}
            resp = chat_complete(
                base_url, model, [{"role": "user", "content": it["prompt"]}],
                max_tokens=min(max_tokens, 1024), temperature=temp, seed=seed,
                enable_thinking=False, response_format=rf, timeout=timeout, api_key=api_key,
            )
            ok, meta = grade_json40_response(resp["content"], it["schema"])
            details.append({"id": it["id"], "ok": ok, "hit_cap": resp["hit_cap"], "completion_tokens": resp["completion_tokens"], **meta})

    elif bench == "diff40":
        items = _load_jsonl(datasets_dir / "diff_40.jsonl")
        for it in items:
            files_txt = "\n\n".join(f"File `{k}`:\n```\n{v}\n```" for k, v in it["base_files"].items())
            prompt = f"{it['prompt']}\n\n{files_txt}\n\nOutput ONLY a valid unified diff (`git apply` compatible) inside a ```diff``` block."
            resp = chat_complete(
                base_url, model, [{"role": "user", "content": prompt}],
                max_tokens=min(max_tokens, 2048), temperature=temp, seed=seed,
                enable_thinking=False, timeout=timeout, api_key=api_key,
            )
            ok, meta = grade_diff40_response(resp["content"], it["base_files"], it.get("check_assertions"))
            details.append({"id": it["id"], "ok": ok, "hit_cap": resp["hit_cap"], "completion_tokens": resp["completion_tokens"], **meta})

    elif bench == "needle256k":
        p_dir = probes_dir if probes_dir is not None else datasets_dir.parent / "probes"
        needles = json.loads((p_dir / "needle_256k_8x.json").read_text(encoding="utf-8"))["needles"]
        for it in needles:
            resp = chat_complete(
                base_url, model, [{"role": "user", "content": it["prompt"]}],
                max_tokens=64, temperature=0.0, seed=seed,
                enable_thinking=False, timeout=max(timeout, 600), api_key=api_key,
            )
            ok = it["secret"].lower() in resp["content"].lower()
            details.append({"id": it["id"], "ok": ok, "hit_cap": resp["hit_cap"], "completion_tokens": resp["completion_tokens"], "depth": it["depth"]})

    else:
        raise ValueError(f"Unknown benchmark: {bench}")

    total = len(details)
    passed = sum(1 for d in details if d["ok"])
    capped = sum(1 for d in details if d["hit_cap"])
    return {
        "benchmark": bench,
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / max(1, total), 6),
        "cap_count": capped,
        "cap_rate": round(capped / max(1, total), 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "details": details,
    }


def compute_paired_mcnemar(ref_res: dict[str, Any], cand_res: dict[str, Any]) -> dict[str, Any]:
    ref_b = ref_res.get("benchmarks") or {}
    cand_b = cand_res.get("benchmarks") or {}
    n_10_ids: list[str] = []
    n_01_ids: list[str] = []
    n_cc = 0
    n_ww = 0
    per_bench: dict[str, Any] = {}
    for bname in sorted(set(ref_b) & set(cand_b)):
        rmap = {d["id"]: bool(d["ok"]) for d in ref_b[bname]["details"]}
        cmap = {d["id"]: bool(d["ok"]) for d in cand_b[bname]["details"]}
        if set(rmap) != set(cmap):
            raise ValueError(f"Mismatched IDs in benchmark {bname}")
        b10 = b01 = bcc = bww = 0
        for iid in rmap:
            rok, cok = rmap[iid], cmap[iid]
            if rok and not cok:
                b10 += 1
                n_10_ids.append(f"{bname}:{iid}")
            elif not rok and cok:
                b01 += 1
                n_01_ids.append(f"{bname}:{iid}")
            elif rok and cok:
                bcc += 1
            else:
                bww += 1
        n_cc += bcc
        n_ww += bww
        per_bench[bname] = {
            "total": len(rmap),
            "ref_passed": ref_b[bname]["passed"],
            "cand_passed": cand_b[bname]["passed"],
            "delta_passed": cand_b[bname]["passed"] - ref_b[bname]["passed"],
            "n_10_degraded": b10,
            "n_01_improved": b01,
            "exact_p": exact_mcnemar_p(b10, b01),
        }
    n_10 = len(n_10_ids)
    n_01 = len(n_01_ids)
    total = n_10 + n_01 + n_cc + n_ww
    return {
        "total_paired": total,
        "n_10_degraded": n_10,
        "n_01_improved": n_01,
        "n_cc": n_cc,
        "n_ww": n_ww,
        "exact_p": exact_mcnemar_p(n_10, n_01),
        "n_10_rate": round(n_10 / max(1, total), 6),
        "per_benchmark": per_bench,
        "degraded_ids": n_10_ids,
        "improved_ids": n_01_ids,
    }


def evaluate_graduation_verdict(
    cand_res: dict[str, Any],
    *,
    ref_res: dict[str, Any] | None = None,
    probes: dict[str, Any] | None = None,
    is_budget_arm: bool = False,
    same_size_ref_probes: dict[str, Any] | None = None,
    same_size_ref_res: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate SKILL.md Section 7 Quality Pass / Warn / Fail / Budget Pass."""
    reasons_fail: list[str] = []
    reasons_warn: list[str] = []
    benches = cand_res.get("benchmarks") or {}

    if ref_res is not None:
        cap_diff_pp = (cand_res["overall_cap_rate"] - ref_res["overall_cap_rate"]) * 100.0
        if cap_diff_pp > 5.0:
            reasons_fail.append(f"cap_rate excess {cap_diff_pp:+.2f} pp > +5.0 pp")
        mc = cand_res.get("paired_mcnemar") or compute_paired_mcnemar(ref_res, cand_res)
        n10, n01, p_val = mc["n_10_degraded"], mc["n_01_improved"], mc["exact_p"]
        if n10 >= n01 + 8 and p_val < 0.05:
            reasons_fail.append(f"McNemar regression n_10={n10} >= n_01+8 ({n01+8}), p={p_val}")
        elif n10 > n01 and p_val < 0.05:
            reasons_warn.append(f"McNemar harm n_10={n10} > n_01={n01}, p={p_val}")
        if mc["total_paired"] >= 400 and mc["n_10_rate"] > 0.05:
            reasons_fail.append(f"n_10/n={mc['n_10_rate']:.4f} > 0.05 on >=400 set")
        pb = mc["per_benchmark"]
        if "lcb60" in pb:
            d = pb["lcb60"]["delta_passed"]
            if d < -2:
                reasons_fail.append(f"LCB-60 delta {d} < -2")
            elif d < -1:
                reasons_warn.append(f"LCB-60 delta {d} == -2 (warn)")
        if "aime24" in pb or "aime25" in pb:
            d_aime = pb.get("aime24", {}).get("delta_passed", 0) + pb.get("aime25", {}).get("delta_passed", 0)
            if d_aime < -2:
                reasons_fail.append(f"AIME 24+25 delta {d_aime} < -2")
            elif d_aime < -1:
                reasons_warn.append(f"AIME 24+25 delta {d_aime} == -2 (warn)")
        if "bfcl120" in pb:
            d_bfcl = pb["bfcl120"]["delta_passed"]
            if d_bfcl < -2:
                reasons_warn.append(f"BFCL-120 delta {d_bfcl} < -2")

    if "needle256k" in benches:
        np_ok = benches["needle256k"]["passed"]
        np_tot = benches["needle256k"]["total"]
        if np_tot == 8:
            if np_ok <= 5:
                reasons_fail.append(f"Needle 256k {np_ok}/8 <= 5/8")
            elif np_ok < 7:
                reasons_fail.append(f"Needle 256k {np_ok}/8 < 7/8")
            elif np_ok == 7:
                reasons_warn.append("Needle 256k 7/8 (< 8/8)")

    if probes is not None:
        ov = probes.get("overall") or probes
        kld_net = ov.get("kld_net")
        stt = ov.get("same_top_token_pct")
        if kld_net is not None:
            if kld_net > 0.10:
                reasons_fail.append(f"KLD_net {kld_net:.4f} > 0.10")
            elif kld_net > 0.05:
                reasons_warn.append(f"KLD_net {kld_net:.4f} in (0.05, 0.10]")
        if stt is not None:
            if stt < 85.0:
                reasons_fail.append(f"Same-Top-Token {stt:.2f}% < 85%")
            elif stt < 88.0:
                reasons_warn.append(f"Same-Top-Token {stt:.2f}% < 88%")
        rt = probes.get("router_top8") or {}
        rj = rt.get("mean_jaccard")
        rj_min = rt.get("min_jaccard")
        if rj is not None:
            if rj < 0.80:
                reasons_fail.append(f"Router Jaccard {rj:.4f} < 0.80")
            elif rj < 0.85:
                reasons_fail.append(f"Router Jaccard {rj:.4f} < 0.85")
            elif rj < 0.90:
                reasons_warn.append(f"Router Jaccard {rj:.4f} < 0.90")
        if rj_min is not None and rj_min < 0.25:
            reasons_fail.append(f"Router min-layer Jaccard {rj_min:.4f} < 0.25 (corrupted/shuffled router layer)")
        gdn = probes.get("gdn_state") or {}
        g512 = (gdn.get("prompt_0") or {}).get("mean_rel_rms")
        g32k = (gdn.get("prompt_1") or {}).get("mean_rel_rms")
        if g512 is not None and g512 > 0.02:
            reasons_warn.append(f"GDN 512 rel RMS {g512:.4f} > 0.02")
        if g32k is not None:
            if g32k > 0.15:
                reasons_fail.append(f"GDN 32k rel RMS {g32k:.4f} > 0.15")
            elif g32k > 0.05:
                reasons_warn.append(f"GDN 32k rel RMS {g32k:.4f} > 0.05")

    budget_pass = False
    if is_budget_arm:
        budget_blockers: list[str] = []
        if probes is not None:
            ov = probes.get("overall") or probes
            rt = probes.get("router_top8") or {}
            gdn = probes.get("gdn_state") or {}
            if (rt.get("mean_jaccard") or 1.0) < 0.80:
                budget_blockers.append("Router Jaccard < 0.80")
            if ((gdn.get("prompt_1") or {}).get("mean_rel_rms") or 0.0) > 0.15:
                budget_blockers.append("GDN 32k rel RMS > 0.15")
            if same_size_ref_probes is not None:
                ref_ov = same_size_ref_probes.get("overall") or same_size_ref_probes
                margin = float(ref_ov.get("kld_net", 0.0)) - float(ov.get("kld_net", 0.0))
                if margin < 0.02:
                    budget_blockers.append(f"KLD_net margin vs same-size baseline {margin:.4f} < 0.02")
        if "needle256k" in benches and benches["needle256k"]["total"] == 8 and benches["needle256k"]["passed"] <= 5:
            budget_blockers.append("Needle 256k <= 5/8")
        if same_size_ref_res is not None:
            ss_mc = compute_paired_mcnemar(same_size_ref_res, cand_res)
            if ss_mc["n_10_degraded"] > ss_mc["n_01_improved"] and ss_mc["exact_p"] < 0.05:
                budget_blockers.append("Lost McNemar to same-size baseline")
        budget_pass = len(budget_blockers) == 0
    else:
        budget_blockers = []

    if not reasons_fail and not reasons_warn:
        status = "QUALITY_PASS"
    elif not reasons_fail:
        status = "QUALITY_WARN"
    elif is_budget_arm and budget_pass:
        status = "BUDGET_PASS"
    else:
        status = "QUALITY_FAIL"

    return {
        "status": status,
        "is_budget_arm": is_budget_arm,
        "budget_pass": budget_pass,
        "budget_blockers": budget_blockers,
        "fail_reasons": reasons_fail,
        "warn_reasons": reasons_warn,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run M5 SKILL.md Section 7 Graduation Gate benchmarks.")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--datasets-dir", required=True)
    ap.add_argument("--probes-dir", default="")
    ap.add_argument("--benchmarks", default=",".join(DEFAULT_BENCHMARKS))
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--probes-json", default="")
    ap.add_argument("--ref-json", default="")
    ap.add_argument("--is-budget-arm", action="store_true")
    ap.add_argument("--same-size-ref-probes", default="")
    ap.add_argument("--same-size-ref-json", default="")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    ds_dir = Path(args.datasets_dir)
    probes_dir = Path(args.probes_dir) if args.probes_dir else None
    model = discover_model(args.base_url, api_key=args.api_key) if args.model in ("", "auto") else args.model
    selected = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for b in selected:
        if b not in ALL_BENCHMARKS:
            raise ValueError(f"Unsupported benchmark {b!r}; allowed: {ALL_BENCHMARKS}")

    bench_results: dict[str, Any] = {}
    tot_items = 0
    tot_passed = 0
    tot_capped = 0
    for b in selected:
        res = _run_benchmark(
            b, args.base_url, model, ds_dir, probes_dir,
            temp=args.temp, seed=args.seed, max_tokens=args.max_tokens,
            enable_thinking=args.enable_thinking, timeout=args.timeout, api_key=args.api_key,
        )
        bench_results[b] = res
        tot_items += res["total"]
        tot_passed += res["passed"]
        tot_capped += res["cap_count"]
        print(f"[{b}] {res['passed']}/{res['total']} ({res['pass_rate']*100:.2f}%) cap={res['cap_count']} ({res['elapsed_s']}s)", flush=True)

    out: dict[str, Any] = {
        "schema": "m5_graduation_eval_v1",
        "model": model,
        "base_url": args.base_url,
        "temp": args.temp,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "enable_thinking": args.enable_thinking,
        "overall_total": tot_items,
        "overall_passed": tot_passed,
        "overall_pass_rate": round(tot_passed / max(1, tot_items), 6),
        "overall_cap_count": tot_capped,
        "overall_cap_rate": round(tot_capped / max(1, tot_items), 6),
        "benchmarks": bench_results,
    }
    ref_res = json.loads(Path(args.ref_json).read_text(encoding="utf-8")) if args.ref_json else None
    probes = json.loads(Path(args.probes_json).read_text(encoding="utf-8")) if args.probes_json else None
    ss_probes = json.loads(Path(args.same_size_ref_probes).read_text(encoding="utf-8")) if args.same_size_ref_probes else None
    ss_res = json.loads(Path(args.same_size_ref_json).read_text(encoding="utf-8")) if args.same_size_ref_json else None

    if ref_res is not None:
        out["paired_mcnemar"] = compute_paired_mcnemar(ref_res, out)
    out["verdict"] = evaluate_graduation_verdict(
        out,
        ref_res=ref_res,
        probes=probes,
        is_budget_arm=args.is_budget_arm,
        same_size_ref_probes=ss_probes,
        same_size_ref_res=ss_res,
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "model": model,
        "overall": f"{tot_passed}/{tot_items}",
        "cap_rate": out["overall_cap_rate"],
        "verdict": out["verdict"]["status"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
