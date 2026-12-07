#!/usr/bin/env python3
"""Tier 4: Real-world multi-turn scenarios, 4-leg A-B-B-A gate, and CLI runner tests (8 tests)."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

_TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import runtime_ctx  # noqa: E402
from e2e_client import TensorFoldClient  # noqa: E402
from e2e_runner import run_abba_gate, run_all_pillars, run_exactness_checks  # noqa: E402
from hygiene import (  # noqa: E402
    check_line_limits_and_comments,
    check_pure_lf,
    parse_lean_check_output,
    parse_nvidia_smi_csv,
    parse_ptxas_log,
    run_roofline_check,
    scan_privacy_leaks,
    validate_ledger_file,
)
from mock_server import EphemeralMockServer, MockConfig  # noqa: E402
from suites.agentic_copy import AGENTIC_TASKS, run_agentic_copy_suite, validate_agentic_output  # noqa: E402
from suites.decode_prefill import run_prompt_reuse  # noqa: E402
from suites.needle import gate_sizes_by_context, run_needle_test  # noqa: E402
from suites.quality_suites import run_code_suite, run_exp224_c3_race, run_hard20_suite, run_math_suite  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestTier4Scenarios(unittest.TestCase):
    client: TensorFoldClient
    model: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.client, cls.model, cls.cfg = runtime_ctx.get_client()

    def test_scenario_01_multiturn_agentic_refactor_and_diff_with_prefix_reuse(self) -> None:
        """Scenario 1: Multi-turn agentic refactor -> edit_file_json -> diff_patch reusing prefix cache."""
        repo_context = ("Module src/router.py routes top_k=4 experts per token.\n" * 60)
        msgs = [
            {"role": "system", "content": "You are a precise coding agent.\n" + repo_context},
            {"role": "user", "content": AGENTIC_TASKS[2]["prompt"]},
        ]
        r1 = self.client.chat(msgs, model=self.model, max_tokens=256, temperature=0.0, seed=201, reasoning_effort="none")
        ok1, _ = validate_agentic_output("edit_file_json", r1.content)
        self.assertTrue(ok1)

        msgs.append({"role": "assistant", "content": r1.content})
        msgs.append({"role": "user", "content": AGENTIC_TASKS[6]["prompt"]})
        r2 = self.client.chat(msgs, model=self.model, max_tokens=256, temperature=0.0, seed=401, reasoning_effort="none")
        ok2, _ = validate_agentic_output("diff_patch", r2.content)
        self.assertTrue(ok2)
        self.assertGreater(r2.cached_tokens / max(1, r2.prompt_tokens), 0.75)

        suite = run_agentic_copy_suite(self.client, self.model, reps=1)
        self.assertTrue(suite["all_valid"])

    def test_scenario_02_long_context_needle_plus_turn2_cached_followup(self) -> None:
        """Scenario 2: Archival needle recall across gated sizes + Turn-2 cached follow-up."""
        _, info = self.client.discover_model()
        discovered_len = int(info.get("max_model_len") or 1048576)
        max_len = self.cfg.max_context if self.cfg.max_context > 0 else discovered_len
        sizes = gate_sizes_by_context((8192, 32768), max_len)
        if max_len >= 9216:
            self.assertTrue(len(sizes) >= 1)
        for sz in sizes:
            res = run_needle_test(self.client, self.model, sz, depth=0.5, turn2_cached=True)
            self.assertTrue(res["passed"])
            self.assertGreaterEqual(res["turn2_reuse_ratio"], 0.90)
        reuse = run_prompt_reuse(self.client, self.model, prefix_tokens=1500, turns=3, interleave_other=True)
        self.assertTrue(reuse["passed"])

    def test_scenario_03_quality_and_exp224_c3_proxy(self) -> None:
        """Scenario 3: Math (100%) + Code (100%) + Hard-20 (>=17/20) + EXP-224 C=3 early cancel."""
        math_res = run_math_suite(self.client, self.model)
        code_res = run_code_suite(self.client, self.model)
        hard_res = run_hard20_suite(self.client, self.model)
        self.assertEqual(math_res["passed"], 10)
        self.assertEqual(code_res["passed"], 5)
        self.assertGreaterEqual(hard_res["total_passed"], 17)

        for effort in ("medium", "high"):
            q = "Find the sum of all prime numbers between 50 and 80. End with FINAL: <number>."
            race = run_exp224_c3_race(self.client, self.model, [{"role": "user", "content": q}], reasoning_effort=effort)
            self.assertEqual(race["ans"], "463")
            self.assertTrue(race["early_cancelled"])
            self.assertEqual(race["reasoning_effort"], effort)

    def test_scenario_04_full_4leg_abba_gate_passes_on_faster_exact_candidate(self) -> None:
        """Scenario 4: 4-leg A1 -> B1 -> B2 -> A2 verifies net speedup + identical C1_SHA."""
        cand_url = runtime_ctx.get_candidate_url()
        cand_client = TensorFoldClient(cand_url, api_key=self.cfg.api_key)
        cand_model = self.cfg.model or cand_client.discover_model()[0]
        abba = run_abba_gate(self.client, cand_client, self.model, cand_model, reps=1, max_tokens=32, min_gain_pct=0.5)
        self.assertTrue(abba["passed"])
        self.assertTrue(abba["pair_wins"])
        self.assertTrue(abba["c1_sha_match"])
        self.assertGreater(abba["gain_pct"], 0.5)

    def test_scenario_05_abba_rejects_regression_and_sha_drift(self) -> None:
        """Scenario 5: Negative control verifying A-B-B-A rejects slower or non-exact candidates."""
        with EphemeralMockServer(MockConfig(speed_scale=2.0)) as base_srv:
            c_base = TensorFoldClient(base_srv.base_url)
            with EphemeralMockServer(MockConfig(speed_scale=0.2)) as slow_srv:
                c_slow = TensorFoldClient(slow_srv.base_url)
                res_slow = run_abba_gate(c_base, c_slow, base_srv.config.model_id, slow_srv.config.model_id, reps=1, max_tokens=32)
                self.assertFalse(res_slow["passed"])
                self.assertFalse(res_slow["pair_wins"])
            with EphemeralMockServer(MockConfig(speed_scale=3.0, break_determinism=True)) as drift_srv:
                c_drift = TensorFoldClient(drift_srv.base_url)
                res_drift = run_abba_gate(c_base, c_drift, base_srv.config.model_id, drift_srv.config.model_id, reps=1, max_tokens=32, require_exact_sha=True)
                self.assertFalse(res_drift["c1_sha_match"])
                self.assertFalse(res_drift["passed"])

    def test_scenario_06_dual_blackwell_roofline_and_telemetry_gate(self) -> None:
        """Scenario 6: Verify sm_120 vs sm_121 roofline ceilings + 300 W power cap + 0 B spills."""
        roofline_py = REPO_ROOT / "scripts" / "roofline.py"
        cfg_json = REPO_ROOT / "configs" / "qwen4_35b_a3b_fp8_config.json"
        if roofline_py.is_file() and cfg_json.is_file():
            r120 = run_roofline_check(roofline_py, cfg_json, "sm120-300w")
            r121 = run_roofline_check(roofline_py, cfg_json, "sm121")
            self.assertAlmostEqual(r120["bw_peak_gbs"], 1792.0)
            self.assertAlmostEqual(r121["bw_peak_gbs"], 273.0)
            self.assertLessEqual(r120["vram_gib"], 96.0)
            self.assertGreaterEqual(r121["vram_gib"], 128.0)

        smi = parse_nvidia_smi_csv("0, 278.00, 300.00, 61\n1, 294.50, 300.00, 65\n", power_limit_w=self.cfg.power_limit_w)
        self.assertTrue(smi["passed"])
        ptx = parse_ptxas_log(
            "ptxas info : Compiling entry 'k' for 'sm_120'\n"
            "ptxas info : Used 48 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        )
        self.assertTrue(ptx["passed"])
        self.assertTrue(parse_lean_check_output("0 violations", 0)["passed"])

    def test_scenario_07_release_hygiene_and_ledger_audit(self) -> None:
        """Scenario 7: Full repo tests/ pure-LF, 0 privacy leaks, <=600 lines, and ledger schema audit."""
        tests_dir = pathlib.Path(__file__).resolve().parent
        self.assertEqual(check_pure_lf(tests_dir), [])
        self.assertEqual(scan_privacy_leaks(tests_dir), [])
        self.assertEqual(check_line_limits_and_comments(sorted(tests_dir.rglob("*.py"))), [])

        with tempfile.TemporaryDirectory() as td:
            ledger = pathlib.Path(td) / "ledger.jsonl"
            row = {
                "id": "BASE-QWEN4-SM120", "parent": "", "timestamp": "2026-12-05T10:00:00Z",
                "model": "Qwen4-35B-A3B-FP8", "hardware": "RTX PRO 6000 sm_120",
                "kind": "baseline", "status": "BASELINE", "hypothesis": "TP=1 baseline",
                "metrics": {
                    "decode_1x_code": 250.0, "decode_3x_code": 550.0, "decode_geo": 370.8,
                    "prefill_16k": 15000, "exact_pass": "PASS", "math_acc": 100.0,
                    "code_pass1": 100.0, "tokens_per_solve": 400.0,
                },
                "kill_criterion": "", "notes": "locked",
            }
            ledger.write_text(json.dumps(row) + "\n", encoding="utf-8", newline="\n")
            self.assertEqual(validate_ledger_file(ledger), [])

    def test_scenario_08_standalone_e2e_runner_mock_cli_and_exactness(self) -> None:
        """Scenario 8: Execute tests/e2e_runner.py --mock-server end-to-end and verify JSON output."""
        exact = run_exactness_checks(self.client, self.model)
        self.assertTrue(exact["passed"])
        with tempfile.TemporaryDirectory() as td:
            out_json = pathlib.Path(td) / "e2e_summary.json"
            runner = pathlib.Path(__file__).resolve().parent / "e2e_runner.py"
            proc = subprocess.run(
                [sys.executable, str(runner), "--mock-server", "--json-out", str(out_json)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"e2e_runner failed: {proc.stderr}\n{proc.stdout}")
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(data["all_passed"])
            self.assertTrue(data["abba"]["passed"])
            self.assertEqual(data["math"]["passed"], 10)
            self.assertEqual(data["code"]["passed"], 5)
            self.assertEqual(data["platform"], "mock")
            self.assertEqual(data["power_limit_w"], 300.0)
            self.assertTrue(data["candidate"]["passed"])

    def test_scenario_09_candidate_b_blindspots_and_max_context_cli_gates(self) -> None:
        """Scenario 9: Candidate B draft/SHA/quality failures, --max-context, and power telemetry gates."""
        with EphemeralMockServer(MockConfig(speed_scale=4.5, break_draft_flag=True)) as bad_draft:
            cb_bad = TensorFoldClient(bad_draft.base_url)
            rep_bad = run_all_pillars(
                self.client, self.model, cand_client=cb_bad, cand_model=bad_draft.config.model_id,
                prefill_sizes=(512,), needle_sizes=(2048,), reps=1,
            )
            self.assertFalse(rep_bad["all_passed"])
            self.assertFalse(rep_bad["candidate"]["exactness"]["passed"])
            self.assertFalse(rep_bad["candidate"]["passed"])

        with EphemeralMockServer(MockConfig(speed_scale=4.5, break_determinism=True)) as bad_sha:
            cb_drift = TensorFoldClient(bad_sha.base_url)
            rep_drift = run_all_pillars(
                self.client, self.model, cand_client=cb_drift, cand_model=bad_sha.config.model_id,
                prefill_sizes=(512,), needle_sizes=(2048,), reps=1, require_exact_cand=True,
            )
            self.assertFalse(rep_drift["all_passed"])
            self.assertFalse(rep_drift["abba"]["passed"])

        rep_ctx = run_all_pillars(
            self.client, self.model, prefill_sizes=(512,), needle_sizes=(4096,),
            max_context=2048, platform="sm120", power_limit_w=300.0,
            nvidia_smi_csv="0, 295.0, 300.0, 62\n",
        )
        self.assertTrue(rep_ctx["all_passed"])
        self.assertEqual(rep_ctx["needles"], [])
        self.assertEqual(rep_ctx["max_context"], 2048)
        self.assertEqual(rep_ctx["platform"], "sm120")
        self.assertTrue(rep_ctx["telemetry"]["passed"])

        rep_over_w = run_all_pillars(
            self.client, self.model, prefill_sizes=(512,), needle_sizes=(2048,),
            platform="sm120", power_limit_w=300.0,
            nvidia_smi_csv="0, 305.0, 300.0, 62\n",
        )
        self.assertFalse(rep_over_w["all_passed"])
        self.assertFalse(rep_over_w["telemetry"]["passed"])

        with EphemeralMockServer(MockConfig(speed_scale=1.0)) as base_a, EphemeralMockServer(MockConfig(speed_scale=4.5, break_quality=True)) as bad_qual:
            ca_mock = TensorFoldClient(base_a.base_url)
            cb_qual = TensorFoldClient(bad_qual.base_url)
            rep_qual = run_all_pillars(
                ca_mock, base_a.config.model_id, cand_client=cb_qual, cand_model=bad_qual.config.model_id,
                prefill_sizes=(512,), needle_sizes=(2048,), reps=1,
            )
            self.assertFalse(rep_qual["all_passed"])
            self.assertTrue(rep_qual["abba"]["passed"])
            self.assertFalse(rep_qual["candidate"]["passed"])

        with EphemeralMockServer(MockConfig(speed_scale=1.0, break_code_only=True)) as bad_h20_code:
            c_h20 = TensorFoldClient(bad_h20_code.base_url)
            rep_h20 = run_all_pillars(
                c_h20, bad_h20_code.config.model_id,
                prefill_sizes=(512,), needle_sizes=(2048,), reps=1,
            )
            self.assertEqual(rep_h20["hard20"]["total_passed"], 18)
            self.assertEqual(rep_h20["hard20"]["code_passed"], 6)
            self.assertFalse(rep_h20["all_passed"])


if __name__ == "__main__":
    unittest.main()
