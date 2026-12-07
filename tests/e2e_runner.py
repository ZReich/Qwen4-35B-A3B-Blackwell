#!/usr/bin/env python3
"""Unified opaque-box E2E verification runner and 4-leg A-B-B-A gate driver."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import subprocess
import sys
import time
import uuid
from typing import Any

_TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from e2e_client import E2EConfig, TensorFoldClient, normalize_base_url
from hygiene import check_line_limits_and_comments, check_pure_lf, parse_nvidia_smi_csv, scan_privacy_leaks
from mock_server import EphemeralMockServer, MockConfig
from suites.agentic_copy import run_agentic_copy_suite
from suites.decode_prefill import run_decode_suite, run_prefill_sweep, run_prompt_reuse
from suites.needle import gate_sizes_by_context, run_needle_test
from suites.quality_suites import run_code_suite, run_exp224_c3_race, run_hard20_suite, run_math_suite


def run_exactness_checks(client: TensorFoldClient, model: str, *, fresh_client: TensorFoldClient | None = None) -> dict[str, Any]:
    """Verify drafted==plain, repeatability, concurrent==serial, cold_vs_warm, and seed!=seed+1."""
    nonce = f"{time.time_ns()}_{uuid.uuid4().hex[:8]}"
    pad = "Prefix cache invariance verification segment with deterministic attention tokens. " * 12
    prompt = "Explain causal attention prefix invariance in two concise sentences."
    msgs_cold = [{"role": "user", "content": f"EXACT_SALT_{nonce}: {pad}{prompt}"}]

    r_draft = client.chat(msgs_cold, model=model, max_tokens=48, temperature=0.0, seed=4321, draft=True, return_token_ids=True, reasoning_effort="none")
    r_plain = client.chat(msgs_cold, model=model, max_tokens=48, temperature=0.0, seed=4321, draft=False, return_token_ids=True, reasoning_effort="none")
    r_repeat = client.chat(msgs_cold, model=model, max_tokens=48, temperature=0.0, seed=4321, draft=True, return_token_ids=True, reasoning_effort="none")

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [
            ex.submit(client.chat, msgs_cold, model=model, max_tokens=48, temperature=0.0, seed=4321, draft=True, return_token_ids=True, reasoning_effort="none")
            for _ in range(3)
        ]
        conc = [f.result() for f in futs]

    # Negative control: seeded sampling with seed vs seed+1 must diverge
    s_a = client.chat([{"role": "user", "content": prompt}], model=model, max_tokens=48, temperature=0.8, top_p=0.95, top_k=20, seed=7, return_token_ids=True, reasoning_effort="none")
    s_b = client.chat([{"role": "user", "content": prompt}], model=model, max_tokens=48, temperature=0.8, top_p=0.95, top_k=20, seed=8, return_token_ids=True, reasoning_effort="none")

    checks = {
        "draft_flag_match": (r_draft.drafts is True) and (r_plain.drafts is False),
        "speculative_counts_match": (r_draft.speculative_drafted or 0) > 0 and r_plain.speculative_drafted == 0,
        "drafted_vs_plain_sha": r_draft.token_sha256 == r_plain.token_sha256 and bool(r_draft.token_sha256),
        "repeatability_sha": r_draft.token_sha256 == r_repeat.token_sha256,
        "solo_vs_concurrent_sha": all(c.token_sha256 == r_draft.token_sha256 for c in conc),
        "token_ids_len_match": isinstance(r_draft.token_ids, list) and len(r_draft.token_ids) == r_draft.completion_tokens,
        "cold_vs_warm_cache": r_draft.cached_tokens <= 32 and r_repeat.cached_tokens > r_draft.cached_tokens,
        "seed_control_diverges": s_a.token_sha256 != s_b.token_sha256,
    }
    if fresh_client is not None:
        r_fresh = fresh_client.chat(msgs_cold, model=model, max_tokens=48, temperature=0.0, seed=4321, draft=True, return_token_ids=True, reasoning_effort="none")
        checks["fresh_vs_resumed"] = (r_fresh.cached_tokens == 0) and (r_fresh.token_sha256 == r_draft.token_sha256)
    return {"passed": all(checks.values()), "checks": checks, "c1_sha": r_draft.token_sha, "token_sha256": r_draft.token_sha256}


def run_abba_gate(
    control_client: TensorFoldClient,
    cand_client: TensorFoldClient,
    model_a: str,
    model_b: str,
    *,
    reps: int = 1,
    max_tokens: int = 64,
    min_gain_pct: float = 0.5,
    require_exact_sha: bool = True,
) -> dict[str, Any]:
    """Run strict 4-leg A1 -> B1 -> B2 -> A2 gate and enforce speedup + exactness."""
    a1 = run_decode_suite(control_client, model_a, max_tokens=max_tokens, reps=reps, include_9bucket=False)
    b1 = run_decode_suite(cand_client, model_b, max_tokens=max_tokens, reps=reps, include_9bucket=False)
    b2 = run_decode_suite(cand_client, model_b, max_tokens=max_tokens, reps=reps, include_9bucket=False)
    a2 = run_decode_suite(control_client, model_a, max_tokens=max_tokens, reps=reps, include_9bucket=False)

    base_avg = (a1["DEC_GEO"] + a2["DEC_GEO"]) / 2.0
    cand_avg = (b1["DEC_GEO"] + b2["DEC_GEO"]) / 2.0
    gain_pct = ((cand_avg - base_avg) / max(1e-6, base_avg)) * 100.0
    noise_pct = (abs(a1["DEC_GEO"] - a2["DEC_GEO"]) / max(1e-6, base_avg)) * 100.0
    pair_wins = (b1["DEC_GEO"] > a1["DEC_GEO"]) and (b2["DEC_GEO"] > a2["DEC_GEO"])
    sha_match = (a1["C1_SHA"] == b1["C1_SHA"] == b2["C1_SHA"] == a2["C1_SHA"])
    tok_shas = [leg.get("C1_TOKEN_SHA256", "") for leg in (a1, b1, b2, a2)]
    if any(tok_shas):
        sha_match = sha_match and (len(set(tok_shas)) == 1 and bool(tok_shas[0]))
    passed = pair_wins and (gain_pct > max(noise_pct, min_gain_pct)) and (sha_match or not require_exact_sha)
    return {
        "passed": passed,
        "legs": {"A1": a1, "B1": b1, "B2": b2, "A2": a2},
        "base_avg": round(base_avg, 2),
        "cand_avg": round(cand_avg, 2),
        "gain_pct": round(gain_pct, 2),
        "noise_pct": round(noise_pct, 2),
        "pair_wins": pair_wins,
        "c1_sha_match": sha_match,
    }


def collect_nvidia_smi_telemetry(
    *,
    ssh_host: str = "",
    nvidia_smi_csv: str = "",
    power_limit_w: float = 300.0,
) -> dict[str, Any] | None:
    """Evaluate GPU power/temp telemetry from inline/file CSV or remote nvidia-smi via SSH."""
    if nvidia_smi_csv:
        p = pathlib.Path(nvidia_smi_csv)
        csv_text = p.read_text(encoding="utf-8") if p.is_file() else nvidia_smi_csv
        return parse_nvidia_smi_csv(csv_text, power_limit_w=power_limit_w)
    if ssh_host:
        cmd = [
            "ssh",
            "-o", "ControlMaster=no",
            "-o", "ControlPath=none",
            "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3",
            "-o", "BatchMode=yes",
            ssh_host,
            "nvidia-smi --query-gpu=index,power.draw,power.limit,temperature.gpu --format=csv,noheader,nounits",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()[:200]
            return {"passed": False, "samples": 0, "violations": [f"ssh nvidia-smi failed ({proc.returncode}): {err}"]}
        return parse_nvidia_smi_csv(proc.stdout, power_limit_w=power_limit_w)
    return None


def run_all_pillars(
    client: TensorFoldClient,
    model: str,
    *,
    cand_client: TensorFoldClient | None = None,
    cand_model: str = "",
    fresh_client: TensorFoldClient | None = None,
    prefill_sizes: tuple[int, ...] = (16384, 32768),
    needle_sizes: tuple[int, ...] = (4096, 16384),
    reps: int = 1,
    min_gain_pct: float = 0.5,
    platform: str = "mock",
    power_limit_w: float = 300.0,
    max_context: int = 0,
    ssh_host: str = "",
    nvidia_smi_csv: str = "",
    require_exact_cand: bool = True,
) -> dict[str, Any]:
    """Execute full 6-pillar opaque-box verification and return structured summary."""
    health = client.health()
    models_resp = client.list_models()
    _, model_info = client.discover_model()
    discovered_max_len = int(model_info.get("max_model_len") or 1048576)
    max_len = max_context if max_context > 0 else discovered_max_len

    decode = run_decode_suite(client, model, max_tokens=64, reps=reps, include_9bucket=True)
    agentic = run_agentic_copy_suite(client, model, reps=reps)
    prefill = run_prefill_sweep(client, model, sizes=prefill_sizes)
    reuse = run_prompt_reuse(client, model, prefix_tokens=1024, turns=3, interleave_other=True)

    gated_needles = gate_sizes_by_context(needle_sizes, max_len)
    needles = [run_needle_test(client, model, sz, depth=0.5, turn2_cached=True) for sz in gated_needles]

    math_res = run_math_suite(client, model)
    code_res = run_code_suite(client, model)
    hard20 = run_hard20_suite(client, model)
    exp224 = run_exp224_c3_race(client, model, [{"role": "user", "content": "Compute (17^3 - 13^3) / 4. End with FINAL: <number>."}], reasoning_effort="medium")
    exact = run_exactness_checks(client, model, fresh_client=fresh_client)

    abba = None
    candidate: dict[str, Any] | None = None
    if cand_client is not None:
        cand_id = cand_model or model
        abba = run_abba_gate(
            client, cand_client, model, cand_id,
            reps=reps, min_gain_pct=min_gain_pct, require_exact_sha=require_exact_cand,
        )
        cand_agentic = run_agentic_copy_suite(cand_client, cand_id, reps=reps)
        cand_needles = [run_needle_test(cand_client, cand_id, sz, depth=0.5, turn2_cached=True) for sz in gated_needles]
        cand_math = run_math_suite(cand_client, cand_id)
        cand_code = run_code_suite(cand_client, cand_id)
        cand_hard20 = run_hard20_suite(cand_client, cand_id)
        cand_exact = run_exactness_checks(cand_client, cand_id, fresh_client=fresh_client)

        parity_msgs = [{"role": "user", "content": "Explain causal attention prefix invariance in two concise sentences."}]
        pa = client.chat(parity_msgs, model=model, max_tokens=48, temperature=0.0, seed=4321, draft=True, return_token_ids=True, reasoning_effort="none")
        pb = cand_client.chat(parity_msgs, model=cand_id, max_tokens=48, temperature=0.0, seed=4321, draft=True, return_token_ids=True, reasoning_effort="none")
        cand_token_sha_match = bool(pa.token_sha256) and (pa.token_sha256 == pb.token_sha256)

        cand_passed = (
            cand_agentic["all_valid"]
            and all(n["passed"] for n in cand_needles)
            and cand_math["passed"] == cand_math["total"]
            and cand_math["passed"] >= math_res["passed"]
            and cand_code["passed"] == cand_code["total"]
            and cand_hard20["total_passed"] >= 17
            and cand_hard20["code_passed"] >= min(7, cand_hard20["code_total"])
            and cand_exact["passed"]
            and (cand_token_sha_match if require_exact_cand else True)
        )
        candidate = {
            "passed": cand_passed,
            "model": cand_id,
            "agentic": cand_agentic,
            "needles": cand_needles,
            "math": {"passed": cand_math["passed"], "total": cand_math["total"]},
            "code": {"passed": cand_code["passed"], "total": cand_code["total"]},
            "hard20": cand_hard20,
            "exactness": cand_exact,
            "token_sha256_parity": cand_token_sha_match,
        }

    telemetry = collect_nvidia_smi_telemetry(
        ssh_host=ssh_host,
        nvidia_smi_csv=nvidia_smi_csv,
        power_limit_w=power_limit_w,
    )

    tests_dir = pathlib.Path(__file__).resolve().parent
    py_files = sorted(tests_dir.rglob("*.py"))
    hygiene = {
        "crlf_errors": check_pure_lf(tests_dir),
        "privacy_errors": scan_privacy_leaks(tests_dir),
        "style_errors": check_line_limits_and_comments(py_files),
    }

    all_passed = (
        health.status == 200
        and models_resp.status == 200
        and agentic["all_valid"]
        and reuse["passed"]
        and all(n["passed"] for n in needles)
        and math_res["passed"] == math_res["total"]
        and code_res["passed"] == code_res["total"]
        and hard20["total_passed"] >= 17
        and hard20["code_passed"] >= min(7, hard20["code_total"])
        and exp224["ans"] == "679"
        and exact["passed"]
        and (abba["passed"] if abba is not None else True)
        and (candidate["passed"] if candidate is not None else True)
        and (telemetry["passed"] if telemetry is not None else True)
        and not hygiene["crlf_errors"]
        and not hygiene["privacy_errors"]
        and not hygiene["style_errors"]
    )
    return {
        "all_passed": all_passed,
        "platform": platform,
        "power_limit_w": power_limit_w,
        "max_context": max_len,
        "require_exact_cand": require_exact_cand,
        "model": model,
        "max_model_len": discovered_max_len,
        "decode": decode,
        "agentic": agentic,
        "prefill": prefill,
        "prompt_reuse": reuse,
        "needles": needles,
        "math": {"passed": math_res["passed"], "total": math_res["total"]},
        "code": {"passed": code_res["passed"], "total": code_res["total"]},
        "hard20": hard20,
        "exp224": exp224,
        "exactness": exact,
        "abba": abba,
        "candidate": candidate,
        "telemetry": telemetry,
        "hygiene": hygiene,
    }


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def main() -> int:
    defaults = E2EConfig.from_env()
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B-Blackwell opaque-box 6-pillar E2E runner")
    ap.add_argument("--base-url", default=defaults.base_url, help="Control A base URL")
    ap.add_argument("--candidate-url", default="", help="Candidate B base URL for 4-leg A-B-B-A")
    ap.add_argument("--fresh-url", default=defaults.fresh_url, help="Cache-disabled endpoint URL")
    ap.add_argument("--model", default=defaults.model, help="Model ID (auto-discovers if omitted)")
    ap.add_argument("--api-key", default=defaults.api_key, help="Optional Bearer token")
    ap.add_argument("--platform", default="", choices=["", "mock", "sm120", "sm121"])
    ap.add_argument("--power-limit-w", type=float, default=defaults.power_limit_w)
    ap.add_argument("--max-context", type=int, default=defaults.max_context)
    ap.add_argument("--ssh-host", default=defaults.ssh_host, help="Optional remote telemetry SSH alias")
    ap.add_argument("--nvidia-smi-csv", default="", help="Optional nvidia-smi CSV path or inline rows")
    ap.add_argument("--allow-lossy", action="store_true", help="Allow Candidate B SHA divergence (lossy mode)")
    ap.add_argument("--mock-server", action="store_true", help="Run offline against EphemeralMockServer")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--prefill-sizes", default="16384,32768")
    ap.add_argument("--needle-sizes", default="4096,16384")
    ap.add_argument("--min-gain-pct", type=float, default=0.5)
    ap.add_argument("--json-out", default="", help="Write JSON report to path")
    args = ap.parse_args()

    pf_sizes = _parse_int_csv(args.prefill_sizes)
    nd_sizes = _parse_int_csv(args.needle_sizes)
    req_exact = not args.allow_lossy

    if args.mock_server:
        platform = args.platform or "mock"
        with (
            EphemeralMockServer(MockConfig(platform=platform, speed_scale=1.0)) as srv_a,
            EphemeralMockServer(MockConfig(platform=platform, speed_scale=4.5)) as srv_b,
            EphemeralMockServer(MockConfig(platform=platform, break_cache=True)) as srv_fresh,
        ):
            ca = TensorFoldClient(srv_a.base_url, api_key=args.api_key)
            cb = TensorFoldClient(srv_b.base_url, api_key=args.api_key)
            cf = TensorFoldClient(srv_fresh.base_url, api_key=args.api_key)
            model_a, _ = ca.discover_model()
            report = run_all_pillars(
                ca, model_a, cand_client=cb, cand_model=model_a, fresh_client=cf,
                prefill_sizes=pf_sizes, needle_sizes=nd_sizes, reps=args.reps,
                min_gain_pct=args.min_gain_pct, platform=platform,
                power_limit_w=args.power_limit_w, max_context=args.max_context,
                nvidia_smi_csv=args.nvidia_smi_csv, require_exact_cand=req_exact,
            )
    else:
        platform = args.platform or (defaults.platform if defaults.platform != "mock" else "sm120")
        ca = TensorFoldClient(normalize_base_url(args.base_url), api_key=args.api_key)
        model_a = args.model or ca.discover_model()[0]
        cb = TensorFoldClient(normalize_base_url(args.candidate_url), api_key=args.api_key) if args.candidate_url else None
        cand_id = (cb.discover_model()[0] if (cb is not None and not args.model) else model_a)
        cf = TensorFoldClient(normalize_base_url(args.fresh_url), api_key=args.api_key) if args.fresh_url else None
        report = run_all_pillars(
            ca, model_a, cand_client=cb, cand_model=cand_id, fresh_client=cf,
            prefill_sizes=pf_sizes, needle_sizes=nd_sizes, reps=args.reps,
            min_gain_pct=args.min_gain_pct, platform=platform,
            power_limit_w=args.power_limit_w, max_context=args.max_context,
            ssh_host=args.ssh_host, nvidia_smi_csv=args.nvidia_smi_csv,
            require_exact_cand=req_exact,
        )

    if args.json_out:
        out_p = pathlib.Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({"all_passed": report["all_passed"], "DEC_GEO": report["decode"]["DEC_GEO"], "GEO_ALL": report["agentic"]["GEO_ALL"], "math": report["math"], "code": report["code"], "hard20_passed": report["hard20"]["total_passed"], "exact": report["exactness"]["passed"], "abba_passed": report["abba"]["passed"] if report["abba"] else None}))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
