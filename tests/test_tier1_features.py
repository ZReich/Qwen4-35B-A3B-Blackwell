#!/usr/bin/env python3
"""Tier 1: Isolated happy-path tests across all 7 feature areas (40 tests)."""
from __future__ import annotations

import json
import pathlib
import sys
import unittest

_TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import runtime_ctx  # noqa: E402
from e2e_client import TensorFoldClient, normalize_base_url  # noqa: E402
from e2e_runner import run_exactness_checks  # noqa: E402
from hygiene import (  # noqa: E402
    check_line_limits_and_comments,
    check_pure_lf,
    parse_nvidia_smi_csv,
    parse_ptxas_log,
    run_roofline_check,
    scan_privacy_leaks,
    validate_ledger_entry,
)
from suites.agentic_copy import run_agentic_copy_suite, validate_agentic_output  # noqa: E402
from suites.decode_prefill import run_decode_suite, run_prefill_sweep, run_prompt_reuse  # noqa: E402
from suites.needle import gate_sizes_by_context, run_needle_test  # noqa: E402
from suites.quality_suites import (  # noqa: E402
    run_code_suite,
    run_exp224_c3_race,
    run_hard20_suite,
    run_math_suite,
    verify_hard20_ground_truth,
    verify_math_suite_ground_truth,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestTier1Features(unittest.TestCase):
    client: TensorFoldClient
    model: str
    _decode_5_cache: dict[str, object] | None = None
    _agentic_cache: dict[str, object] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.client, cls.model, cls.cfg = runtime_ctx.get_client()
        cls._decode_5_cache = None
        cls._agentic_cache = None

    @classmethod
    def _get_decode_5(cls) -> dict[str, object]:
        if cls._decode_5_cache is None:
            cls._decode_5_cache = run_decode_suite(cls.client, cls.model, max_tokens=24, reps=1, include_9bucket=False)
        return cls._decode_5_cache

    @classmethod
    def _get_agentic(cls) -> dict[str, object]:
        if cls._agentic_cache is None:
            cls._agentic_cache = run_agentic_copy_suite(cls.client, cls.model, reps=1)
        return cls._agentic_cache

    # --- F1: Serving & OpenAI HTTP/SSE Discovery (6 tests) ---
    def test_f1_01_health_endpoint(self) -> None:
        r = self.client.health()
        self.assertEqual(r.status, 200)
        self.assertEqual(r.data["status"], "ok")
        self.assertGreaterEqual(r.data.get("max_batch_size", 1), 1)

    def test_f1_02_models_list_capabilities(self) -> None:
        r = self.client.list_models()
        self.assertEqual(r.status, 200)
        self.assertEqual(r.data["object"], "list")
        first = r.data["data"][0]
        self.assertIn("max_model_len", first)
        self.assertIn("capabilities", first)
        self.assertIn("reasoning", first)

    def test_f1_03_model_by_id(self) -> None:
        r = self.client.get_model(self.model)
        self.assertEqual(r.status, 200)
        self.assertEqual(r.data["id"], self.model)

    def test_f1_04_tokenize_detokenize_roundtrip(self) -> None:
        sample = "Qwen4 hybrid GDN + QSA telemetry check 123."
        tok = self.client.tokenize(prompt=sample, add_special_tokens=False, return_token_strs=True)
        self.assertGreater(tok["count"], 0)
        self.assertEqual(tok["count"], len(tok["tokens"]))
        self.assertIn("token_strs", tok)
        detok = self.client.detokenize(tok["tokens"])
        self.assertEqual(detok["prompt"], sample)

    def test_f1_05_apply_template_thinking_toggle(self) -> None:
        msgs = [{"role": "user", "content": "Hello"}]
        t_on = self.client.apply_template(msgs, reasoning_effort="medium")
        t_off = self.client.apply_template(msgs, reasoning_effort="none")
        self.assertIn("Hello", t_on["prompt"])
        self.assertIn("<think>", t_on["prompt"])
        self.assertNotIn("<think></think>", t_on["prompt"])
        self.assertTrue("<think></think>" in t_off["prompt"] or "<think>" not in t_off["prompt"])

    def test_f1_06_chat_sse_and_nonstream(self) -> None:
        msgs = [{"role": "user", "content": "Say OK."}]
        r_json = self.client.chat(msgs, model=self.model, max_tokens=16, stream=False, reasoning_effort="none")
        r_sse = self.client.chat(msgs, model=self.model, max_tokens=16, stream=True, reasoning_effort="none")
        self.assertEqual(r_json.content.strip().rstrip("."), "OK")
        self.assertEqual(r_sse.content.strip().rstrip("."), "OK")
        self.assertGreater(r_sse.sse_events, 0)
        self.assertEqual(r_json.token_sha256, r_sse.token_sha256)

    # --- F2: Pillar 1 Decode Throughput & Exactness Metadata (6 tests) ---
    def test_f2_01_c1_greedy_code_sha(self) -> None:
        res = self._get_decode_5()
        self.assertGreater(res["C1"], 0.0)
        self.assertEqual(len(res["C1_SHA"]), 12)

    def test_f2_02_c2_c3_concurrent_streams(self) -> None:
        res = self._get_decode_5()
        self.assertGreater(res["C2"], 0.0)
        self.assertGreater(res["C3"], 0.0)

    def test_f2_03_s1_s2_sampled_streams(self) -> None:
        res = self._get_decode_5()
        self.assertGreater(res["S1"], 0.0)
        self.assertGreater(res["S2"], 0.0)

    def test_f2_04_dec_geo_5bucket(self) -> None:
        res = self._get_decode_5()
        expected = (res["C1"] * res["C2"] * res["C3"] * res["S1"] * res["S2"]) ** (1.0 / 5.0)
        self.assertAlmostEqual(res["DEC_GEO"], round(expected, 2), delta=0.05)

    def test_f2_05_climb_geo_9bucket_with_t3(self) -> None:
        res = run_decode_suite(self.client, self.model, max_tokens=24, reps=1, include_9bucket=True)
        for k in ("P1", "P2", "P3", "S3", "T3", "climb_geo"):
            self.assertGreater(res[k], 0.0)

    def test_f2_06_completions_endpoint_prompt(self) -> None:
        prompt = self.client.apply_template([{"role": "user", "content": "Say OK."}], reasoning_effort="none")["prompt"]
        r = self.client.completions(prompt, model=self.model, max_tokens=16, temperature=0.0, seed=11, return_token_ids=True)
        self.assertEqual(r.content.strip().rstrip("."), "OK")
        self.assertIsInstance(r.token_ids, list)
        self.assertEqual(len(r.token_ids), r.completion_tokens)

    # --- F3: Pillar 2 Agentic Coding & Tool Calling (6 tests) ---
    def test_f3_01_code_refactor_py_and_zig(self) -> None:
        res = self._get_agentic()
        self.assertTrue(res["tasks"]["code_refactor_py"]["valid"])
        self.assertTrue(res["tasks"]["code_refactor_zig"]["valid"])

    def test_f3_02_edit_file_json_schema(self) -> None:
        res = self._get_agentic()
        self.assertTrue(res["tasks"]["edit_file_json_py"]["valid"])
        self.assertTrue(res["tasks"]["edit_file_json_zig"]["valid"])

    def test_f3_03_write_file_json_schema(self) -> None:
        res = self._get_agentic()
        self.assertTrue(res["tasks"]["write_file_json_py"]["valid"])
        self.assertTrue(res["tasks"]["write_file_json_zig"]["valid"])

    def test_f3_04_diff_patch_unified_headers(self) -> None:
        res = self._get_agentic()
        self.assertTrue(res["tasks"]["diff_patch_py"]["valid"])
        self.assertTrue(res["tasks"]["diff_patch_zig"]["valid"])

    def test_f3_05_geo_all_raw_json_metrics(self) -> None:
        res = self._get_agentic()
        self.assertTrue(res["all_valid"])
        self.assertGreater(res["GEO_ALL"], 0.0)
        self.assertGreater(res["GEO_RAW"], 0.0)
        self.assertGreater(res["GEO_JSON"], 0.0)
        self.assertGreater(res["AGG"], 0.0)

    def test_f3_06_native_tools_and_tool_choice(self) -> None:
        tools = [{
            "type": "function",
            "function": {
                "name": "apply_patch",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}},
            },
        }]
        r = self.client.chat(
            [{"role": "user", "content": "Patch src/router.py"}],
            model=self.model,
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "apply_patch"}},
            max_tokens=128,
            reasoning_effort="none",
        )
        self.assertEqual(r.finish_reason, "tool_calls")
        self.assertEqual(len(r.tool_calls), 1)
        self.assertEqual(r.tool_calls[0]["function"]["name"], "apply_patch")
        args = json.loads(r.tool_calls[0]["function"]["arguments"])
        self.assertIn("path", args)

    # --- F4: Pillar 3 Prefill & Prefix Reuse (5 tests) ---
    def test_f4_01_salted_prefill_16k_cold(self) -> None:
        res = run_prefill_sweep(self.client, self.model, sizes=(16384,))
        b = res["buckets"]["16384"]
        self.assertLessEqual(b["cached_tokens"], 32)
        self.assertGreater(b["prompt_tokens"], 12000)
        self.assertGreater(b["tok_s"], 0.0)

    def test_f4_02_salted_prefill_32k_and_64k(self) -> None:
        res = run_prefill_sweep(self.client, self.model, sizes=(32768, 65536))
        self.assertLessEqual(res["buckets"]["32768"]["cached_tokens"], 32)
        self.assertLessEqual(res["buckets"]["65536"]["cached_tokens"], 32)

    def test_f4_03_prefill_geo_positive(self) -> None:
        res = run_prefill_sweep(self.client, self.model, sizes=(8192, 16384))
        self.assertGreater(res["prefill_geo"], 0.0)

    def test_f4_04_prompt_reuse_multiturn_90pct(self) -> None:
        res = run_prompt_reuse(self.client, self.model, prefix_tokens=1500, turns=3, interleave_other=False, min_reuse=0.90)
        self.assertEqual(res["cold_cached"], 0)
        self.assertTrue(res["passed"])
        self.assertGreaterEqual(res["min_ratio"], 0.90)

    def test_f4_05_prompt_reuse_interleaved_other(self) -> None:
        res = run_prompt_reuse(self.client, self.model, prefix_tokens=1500, turns=3, interleave_other=True, min_reuse=0.90)
        self.assertTrue(res["passed"])

    # --- F5: Pillar 4 Long-Context Needles (5 tests) ---
    def test_f5_01_needle_4k_50pct_depth(self) -> None:
        res = run_needle_test(self.client, self.model, 4096, depth=0.5)
        self.assertTrue(res["passed"])

    def test_f5_02_needle_16k_50pct_depth(self) -> None:
        res = run_needle_test(self.client, self.model, 16384, depth=0.5)
        self.assertTrue(res["passed"])

    def test_f5_03_needle_turn2_cached_decode(self) -> None:
        res = run_needle_test(self.client, self.model, 8192, depth=0.5, turn2_cached=True)
        self.assertTrue(res["passed"])
        self.assertGreater(res["turn2_cached_tokens"], 0)

    def test_f5_04_needle_depth_variants_10_90(self) -> None:
        r1 = run_needle_test(self.client, self.model, 4096, depth=0.1)
        r2 = run_needle_test(self.client, self.model, 4096, depth=0.9)
        self.assertTrue(r1["passed"] and r2["passed"])

    def test_f5_05_needle_context_gating_4k_to_1m(self) -> None:
        sizes = (135000, 262144, 524288, 1048576)
        self.assertEqual(gate_sizes_by_context(sizes, 131072), [])
        self.assertEqual(gate_sizes_by_context(sizes, 262144), [135000])
        self.assertEqual(gate_sizes_by_context(sizes, 1048576), [135000, 262144, 524288])
        _, info = self.client.discover_model()
        discovered_len = int(info.get("max_model_len") or 1048576)
        effective_len = self.cfg.max_context if self.cfg.max_context > 0 else discovered_len
        gated_live = gate_sizes_by_context(sizes, effective_len)
        self.assertEqual(gated_live, [s for s in sizes if s + 1024 <= effective_len])

    # --- F6: Pillar 5 Quality, Exactness & EXP-224 (6 tests) ---
    def test_f6_01_math_suite_10_of_10(self) -> None:
        verify_math_suite_ground_truth()
        res = run_math_suite(self.client, self.model)
        self.assertEqual(res["passed"], 10)
        self.assertEqual(res["acc_pct"], 100.0)

    def test_f6_02_code_suite_5_of_5_subprocess(self) -> None:
        res = run_code_suite(self.client, self.model)
        self.assertEqual(res["passed"], 5)
        self.assertEqual(res["pass_pct"], 100.0)

    def test_f6_03_hard20_ground_truth_and_eval(self) -> None:
        verify_hard20_ground_truth()
        res = run_hard20_suite(self.client, self.model)
        self.assertEqual(res["total"], 20)
        self.assertGreaterEqual(res["total_passed"], 17)
        self.assertGreaterEqual(res["code_passed"], min(7, res["code_total"]))

    def test_f6_04_exactness_drafted_vs_plain_and_concurrent(self) -> None:
        res = run_exactness_checks(self.client, self.model)
        self.assertTrue(res["checks"]["draft_flag_match"])
        self.assertTrue(res["checks"]["drafted_vs_plain_sha"])
        self.assertTrue(res["checks"]["solo_vs_concurrent_sha"])

    def test_f6_05_exactness_seed_control_diverges(self) -> None:
        res = run_exactness_checks(self.client, self.model)
        self.assertTrue(res["checks"]["seed_control_diverges"])

    def test_f6_06_exp224_c3_race_configurable_effort(self) -> None:
        q = "Compute the exact integer value of (17^3 - 13^3) / 4. End your reply with FINAL: <number>."
        res = run_exp224_c3_race(self.client, self.model, [{"role": "user", "content": q}], reasoning_effort="high")
        self.assertEqual(res["ans"], "679")
        self.assertEqual(res["reasoning_effort"], "high")
        self.assertTrue(res["early_cancelled"])

    # --- F7: Power, Hygiene, Roofline & Ledger (6 tests) ---
    def test_f7_01_pure_lf_repo_check(self) -> None:
        tests_dir = pathlib.Path(__file__).resolve().parent
        self.assertEqual(check_pure_lf(tests_dir), [])

    def test_f7_02_privacy_leak_zero_repo_check(self) -> None:
        tests_dir = pathlib.Path(__file__).resolve().parent
        self.assertEqual(scan_privacy_leaks(tests_dir), [])

    def test_f7_03_ptxas_zero_spill_parser(self) -> None:
        sample = (
            "ptxas info    : Compiling entry function 'qwen4_fp8' for 'sm_120'\n"
            "ptxas info    : Used 64 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Compiling entry function 'qwen4_fp8' for 'sm_121a'\n"
            "ptxas info    : Used 64 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        )
        res = parse_ptxas_log(sample)
        self.assertTrue(res["passed"])
        self.assertEqual(res["arches"], ["sm_120", "sm_121a"])

    def test_f7_04_nvidia_smi_300w_70c_parser(self) -> None:
        csv = "0, 284.15, 300.00, 62\n1, 291.40, 300.00, 64\n"
        res = parse_nvidia_smi_csv(csv, power_limit_w=300.0, max_temp_c=70.0)
        self.assertTrue(res["passed"])
        self.assertEqual(res["samples"], 2)

    def test_f7_05_ledger_schema_valid_entry(self) -> None:
        entry = {
            "id": "EXP-001", "parent": "BASE-QWEN4", "timestamp": "2026-12-05T10:00:00Z",
            "model": "Qwen4-35B-A3B-FP8", "hardware": "RTX PRO 6000 sm_120",
            "kind": "speed_climb", "status": "KEPT", "hypothesis": "qmmf projection",
            "metrics": {
                "decode_1x_code": 280.0, "decode_3x_code": 610.0, "decode_geo": 413.3,
                "prefill_16k": 18000, "exact_pass": "PASS", "math_acc": 100.0,
                "code_pass1": 100.0, "tokens_per_solve": 450.0,
            },
            "kill_criterion": "regression > 0%", "notes": "verified",
        }
        self.assertEqual(validate_ledger_entry(entry), [])

    def test_f7_06_roofline_sm120_and_sm121_ceilings(self) -> None:
        roofline_py = REPO_ROOT / "scripts" / "roofline.py"
        cfg_json = REPO_ROOT / "configs" / "qwen4_35b_a3b_fp8_config.json"
        if not roofline_py.is_file() or not cfg_json.is_file():
            self.skipTest("roofline.py or qwen4 config not found")
        r120 = run_roofline_check(roofline_py, cfg_json, "sm120-300w")
        r121 = run_roofline_check(roofline_py, cfg_json, "sm121")
        self.assertEqual(r120["architecture_mode"], "qwen4_moe")
        self.assertGreater(r120["decode_eff_tok_s"], r121["decode_eff_tok_s"])
        self.assertEqual(normalize_base_url("http://127.0.0.1:8881/v1/"), "http://127.0.0.1:8881")
        self.assertEqual(check_line_limits_and_comments([pathlib.Path(__file__)]), [])
        ok, _ = validate_agentic_output("diff_patch", "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n")
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
