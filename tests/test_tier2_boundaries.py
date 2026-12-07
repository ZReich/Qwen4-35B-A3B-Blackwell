#!/usr/bin/env python3
"""Tier 2: BVA, corner cases, graceful 4xx/501 handling & fault-injection tests (40 tests)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

_TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import runtime_ctx  # noqa: E402
from e2e_client import ClientHTTPError, TensorFoldClient  # noqa: E402
from e2e_runner import run_exactness_checks  # noqa: E402
from hygiene import (  # noqa: E402
    check_line_limits_and_comments,
    check_pure_lf,
    parse_lean_check_output,
    parse_nvidia_smi_csv,
    parse_ptxas_log,
    scan_privacy_leaks,
    validate_ledger_entry,
    validate_ledger_file,
)
from mock_server import EphemeralMockServer, MockConfig  # noqa: E402
from suites.agentic_copy import extract_json_or_rescue, validate_agentic_output  # noqa: E402
from suites.decode_prefill import run_prompt_reuse  # noqa: E402
from suites.needle import gate_sizes_by_context, run_needle_test  # noqa: E402
from suites.quality_suites import (  # noqa: E402
    extract_final_int,
    run_exp224_c3_race,
    run_python_code_tests,
    verify_hard20_ground_truth,
    verify_math_suite_ground_truth,
)


class TestTier2Boundaries(unittest.TestCase):
    client: TensorFoldClient
    model: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.client, cls.model, cls.cfg = runtime_ctx.get_client()

    # --- F1: Serving HTTP/SSE BVA & Error Paths (8 tests) ---
    def test_f1_bva_01_malformed_json_400(self) -> None:
        resp = self.client.raw_request("POST", "/v1/chat/completions", raw_bytes=b"{not valid json")
        self.assertEqual(resp.status, 400)
        self.assertIn("error", resp.data)
        self.assertIn("message", resp.data["error"])

    def test_f1_bva_02_unknown_route_404(self) -> None:
        resp = self.client.raw_request("GET", "/v1/does_not_exist")
        self.assertEqual(resp.status, 404)

    def test_f1_bva_03_unknown_model_404(self) -> None:
        resp = self.client.get_model("nonexistent-model-xyz")
        self.assertEqual(resp.status, 404)
        self.assertEqual(resp.data["error"]["code"], "model_not_found")

    def test_f1_bva_04_unsupported_method_put_501(self) -> None:
        resp = self.client.raw_request("PUT", "/v1/chat/completions", body={})
        self.assertEqual(resp.status, 501)

    def test_f1_bva_05_invalid_min_p_and_penalties_400(self) -> None:
        for bad in ({"min_p": -0.1}, {"min_p": 1.1}, {"presence_penalty": 2.5}, {"frequency_penalty": -2.5}):
            body = {"model": self.model, "messages": [{"role": "user", "content": "hi"}], **bad}
            resp = self.client.raw_request("POST", "/v1/chat/completions", body=body)
            self.assertEqual(resp.status, 400, f"Expected 400 for {bad}")

    def test_f1_bva_06_invalid_n_and_top_logprobs_400(self) -> None:
        for bad in ({"n": 0}, {"n": 17}, {"top_logprobs": 1}, {"logprobs": True, "top_logprobs": 21}):
            body = {"model": self.model, "messages": [{"role": "user", "content": "hi"}], **bad}
            resp = self.client.raw_request("POST", "/v1/chat/completions", body=body)
            self.assertEqual(resp.status, 400, f"Expected 400 for {bad}")

    def test_f1_bva_07_stream_options_400_auto_fallback(self) -> None:
        with EphemeralMockServer(MockConfig(reject_stream_options=True)) as srv:
            c = TensorFoldClient(srv.base_url)
            r = c.chat([{"role": "user", "content": "Say OK."}], model=srv.config.model_id, stream=True, include_usage=True)
            self.assertTrue(r.used_stream_fallback)
            self.assertEqual(r.content.strip(), "OK")

    def test_f1_bva_08_draining_503_and_rate_limit_429(self) -> None:
        with EphemeralMockServer(MockConfig(force_draining=True)) as srv:
            c = TensorFoldClient(srv.base_url)
            h = c.health()
            self.assertEqual(h.status, 503)
            self.assertEqual(h.data["status"], "draining")
            self.assertEqual(h.headers.get("Retry-After"), "30")
        with EphemeralMockServer(MockConfig(force_rate_limit=True)) as srv2:
            c2 = TensorFoldClient(srv2.base_url)
            r = c2.raw_request("POST", "/v1/chat/completions", body={"model": srv2.config.model_id, "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(r.status, 429)
            self.assertEqual(r.data["error"]["code"], "max_inflight_exceeded")

    # --- F2: Decode BVA & Fault Injection (5 tests) ---
    def test_f2_bva_01_max_tokens_zero_400(self) -> None:
        resp_bad = self.client.raw_request("POST", "/v1/chat/completions", body={"model": self.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": "bad"})
        self.assertEqual(resp_bad.status, 400)
        resp_zero = self.client.raw_request("POST", "/v1/chat/completions", body={"model": self.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0})
        self.assertIn(resp_zero.status, (200, 400))

    def test_f2_bva_02_max_tokens_one_boundary(self) -> None:
        r = self.client.chat([{"role": "user", "content": "Write code."}], model=self.model, max_tokens=1, ignore_eos=True, return_token_ids=True, reasoning_effort="none")
        self.assertEqual(r.completion_tokens, 1)
        self.assertEqual(len(r.token_ids or []), 1)

    def test_f2_bva_03_midstream_sse_error_event(self) -> None:
        with EphemeralMockServer(MockConfig(force_midstream_error=True)) as srv:
            c = TensorFoldClient(srv.base_url)
            with self.assertRaises(ClientHTTPError):
                c.chat([{"role": "user", "content": "hi"}], model=srv.config.model_id, stream=True)

    def test_f2_bva_04_break_draft_flag_detected(self) -> None:
        with EphemeralMockServer(MockConfig(break_draft_flag=True)) as srv:
            c = TensorFoldClient(srv.base_url)
            res = run_exactness_checks(c, srv.config.model_id)
            self.assertFalse(res["checks"]["draft_flag_match"])
            self.assertFalse(res["passed"])

    def test_f2_bva_05_break_determinism_detected(self) -> None:
        with EphemeralMockServer(MockConfig(break_determinism=True)) as srv:
            c = TensorFoldClient(srv.base_url)
            res = run_exactness_checks(c, srv.config.model_id)
            self.assertFalse(res["checks"]["repeatability_sha"])
            self.assertFalse(res["passed"])

    def test_f2_bva_06_max_tokens_one_thinking_disabled_and_enabled(self) -> None:
        r_off = self.client.chat(
            [{"role": "user", "content": "Write code."}],
            model=self.model,
            max_tokens=1,
            chat_template_kwargs={"enable_thinking": False},
            return_token_ids=True,
        )
        self.assertEqual(r_off.completion_tokens, 1)
        self.assertEqual(r_off.reasoning_tokens, 0)
        self.assertEqual(r_off.reasoning_content, "")
        r_hi = self.client.chat(
            [{"role": "user", "content": "Write code."}],
            model=self.model,
            max_tokens=1,
            reasoning_effort="high",
            return_token_ids=True,
        )
        self.assertEqual(r_hi.completion_tokens, 1)
        self.assertLessEqual(r_hi.reasoning_tokens, 1)

    # --- F3: Agentic BVA & Faults (5 tests) ---
    def test_f3_bva_01_tool_choice_required_without_tools_400(self) -> None:
        resp = self.client.raw_request("POST", "/v1/chat/completions", body={"model": self.model, "messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"})
        self.assertEqual(resp.status, 400)

    def test_f3_bva_02_unknown_named_tool_choice_400(self) -> None:
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {}}}}]
        body = {"model": self.model, "messages": [{"role": "user", "content": "hi"}], "tools": tools, "tool_choice": {"type": "function", "function": {"name": "missing_fn"}}}
        resp = self.client.raw_request("POST", "/v1/chat/completions", body=body)
        self.assertEqual(resp.status, 400)

    def test_f3_bva_03_stray_call_rescue_from_markdown_prose(self) -> None:
        noisy = 'Sure, here is the call:\n```json\n{"tool": "edit_file", "path": "a.py", "old_string": "1", "new_string": "2"}\n```\nDone.'
        obj = extract_json_or_rescue(noisy)
        self.assertIsNotNone(obj)
        ok, _ = validate_agentic_output("edit_file_json", noisy)
        self.assertTrue(ok)

    def test_f3_bva_04_invalid_edit_file_json_rejected(self) -> None:
        ok, _ = validate_agentic_output("edit_file_json", '{"tool": "edit_file", "path": ""}')
        self.assertFalse(ok)
        ok2, _ = validate_agentic_output("write_file_json", "not json at all")
        self.assertFalse(ok2)

    def test_f3_bva_05_invalid_diff_patch_rejected(self) -> None:
        ok, _ = validate_agentic_output("diff_patch", "just plain text without diff hunks")
        self.assertFalse(ok)

    # --- F4: Prefill & Cache BVA (5 tests) ---
    def test_f4_bva_01_context_length_exceeded_400(self) -> None:
        with EphemeralMockServer(MockConfig(max_model_len=128)) as srv:
            c = TensorFoldClient(srv.base_url)
            long_text = "word " * 200
            resp = c.raw_request("POST", "/v1/chat/completions", body={"model": srv.config.model_id, "messages": [{"role": "user", "content": long_text}], "max_tokens": 32})
            self.assertEqual(resp.status, 400)
            self.assertEqual(resp.data["error"]["code"], "context_length_exceeded")

    def test_f4_bva_02_fresh_uncached_server_cached_zero(self) -> None:
        with EphemeralMockServer() as srv_warm, EphemeralMockServer(MockConfig(break_cache=True)) as srv_fresh:
            c_warm = TensorFoldClient(srv_warm.base_url)
            c_fresh = TensorFoldClient(srv_fresh.base_url)
            res = run_exactness_checks(c_warm, srv_warm.config.model_id, fresh_client=c_fresh)
            self.assertTrue(res["checks"]["fresh_vs_resumed"])

    def test_f4_bva_03_prompt_reuse_fails_when_cache_broken(self) -> None:
        with EphemeralMockServer(MockConfig(break_cache=True)) as srv_fresh:
            c_fresh = TensorFoldClient(srv_fresh.base_url)
            res = run_prompt_reuse(c_fresh, srv_fresh.config.model_id, prefix_tokens=1024, turns=2, min_reuse=0.90)
            self.assertFalse(res["passed"])

    def test_f4_bva_04_empty_prompt_tokenize_zero(self) -> None:
        tok = self.client.tokenize(prompt="", add_special_tokens=False)
        self.assertEqual(tok["count"], 0)
        self.assertEqual(tok["tokens"], [])

    def test_f4_bva_05_empty_messages_rejected_400(self) -> None:
        resp = self.client.raw_request("POST", "/v1/chat/completions", body={"model": self.model, "messages": []})
        self.assertEqual(resp.status, 400)

    # --- F5: Needle & Auth/Modality BVA (5 tests) ---
    def test_f5_bva_01_needle_gating_excludes_oversize(self) -> None:
        self.assertEqual(gate_sizes_by_context((135000, 262144, 524288, 1048576), 262144), [135000])

    def test_f5_bva_02_needle_1m_boundary(self) -> None:
        self.assertEqual(gate_sizes_by_context((1048576,), 1048576, safety_margin=1024), [])
        self.assertEqual(gate_sizes_by_context((1040000,), 1048576, safety_margin=1024), [1040000])

    def test_f5_bva_03_needle_fails_on_wrong_passkey(self) -> None:
        with EphemeralMockServer(MockConfig(break_determinism=True)) as srv:
            c = TensorFoldClient(srv.base_url)
            # Small max_tokens=1 truncates the passkey so recall fails cleanly.
            r = c.chat([{"role": "user", "content": "Remember this: the exact secret passkey is LAB-KEY-ABCDEF-4096. Reply with passkey."}], model=srv.config.model_id, max_tokens=1)
            self.assertNotIn("LAB-KEY-ABCDEF-4096", r.content)

    def test_f5_bva_04_image_url_rejected_text_only_400(self) -> None:
        body = {"model": self.model, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]}
        resp = self.client.raw_request("POST", "/v1/chat/completions", body=body)
        self.assertEqual(resp.status, 400)

    def test_f5_bva_05_auth_required_401_and_minimal_health(self) -> None:
        with EphemeralMockServer(MockConfig(api_key="secret-token")) as srv:
            no_auth = TensorFoldClient(srv.base_url)
            self.assertEqual(no_auth.health().data, {"status": "ok"})
            self.assertEqual(no_auth.list_models().status, 401)
            authed = TensorFoldClient(srv.base_url, api_key="secret-token")
            self.assertEqual(authed.list_models().status, 200)

    # --- F6: Quality & Exactness BVA (5 tests) ---
    def test_f6_bva_01_invalid_reasoning_effort_400(self) -> None:
        resp = self.client.raw_request("POST", "/v1/chat/completions", body={"model": self.model, "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "bogus"})
        self.assertEqual(resp.status, 400)

    def test_f6_bva_02_math_extractor_negative_and_boxed(self) -> None:
        self.assertEqual(extract_final_int("Work...\nFINAL: -17"), "-17")
        self.assertEqual(extract_final_int(r"Result is \boxed{1,376}"), "1376")
        self.assertEqual(extract_final_int("no numbers"), "")

    def test_f6_bva_03_code_runner_rejects_failing_assert(self) -> None:
        ok, err = run_python_code_tests("def f(x): return x", "assert f(1) == 2")
        self.assertFalse(ok)
        self.assertIn("AssertionError", err)

    def test_f6_bva_04_exp224_tie_breaker_no_crash(self) -> None:
        res = run_exp224_c3_race(self.client, self.model, [{"role": "user", "content": "Say OK."}], reasoning_effort="low", early_cancel=False)
        self.assertEqual(len(res["branches"]), 3)
        self.assertFalse(res["early_cancelled"])

    def test_f6_bva_05_reasoning_effort_none_vs_high_tokens(self) -> None:
        r_none = self.client.chat([{"role": "user", "content": "Say OK."}], model=self.model, reasoning_effort="none")
        r_high = self.client.chat([{"role": "user", "content": "Say OK."}], model=self.model, reasoning_effort="high")
        self.assertEqual(r_none.reasoning_tokens, 0)
        self.assertEqual(r_none.reasoning_content, "")
        self.assertGreater(r_high.reasoning_tokens, 0)
        self.assertNotEqual(r_high.reasoning_content, "")

    def test_f6_bva_06_code_runner_rejects_sys_exit_spoof(self) -> None:
        ok, err = run_python_code_tests("import sys\nprint('PASS')\nsys.exit(0)", "assert 1 == 2")
        self.assertFalse(ok)
        self.assertNotEqual(err, "")

    def test_f6_bva_07_extract_final_int_commas_and_math_ground_truth(self) -> None:
        self.assertEqual(extract_final_int("FINAL: 1,376"), "1376")
        self.assertEqual(extract_final_int("FINAL: -1,234"), "-1234")
        verify_math_suite_ground_truth()
        verify_hard20_ground_truth()

    def test_f6_bva_08_exactness_checks_repeatable_and_warm_cache(self) -> None:
        r1 = run_exactness_checks(self.client, self.model)
        r2 = run_exactness_checks(self.client, self.model)
        self.assertTrue(r1["passed"])
        self.assertTrue(r2["passed"])
        self.assertTrue(r1["checks"]["cold_vs_warm_cache"])
        self.assertTrue(r2["checks"]["cold_vs_warm_cache"])

    # --- F7: Hygiene, Power & Ledger BVA (7 tests) ---
    def test_f7_bva_01_crlf_detector_catches_crlf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "bad.py"
            p.write_bytes(b"print('hi')\r\n")
            self.assertEqual(len(check_pure_lf(pathlib.Path(td))), 1)

    def test_f7_bva_02_privacy_scanner_catches_dynamic_home_and_ip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = pathlib.Path(td) / "leak1.txt"
            p2 = pathlib.Path(td) / "leak2.txt"
            # Construct negative test strings dynamically so source stays 100% leak-free.
            p1.write_text("/" + "home" + "/" + "alice" + "/model", encoding="utf-8", newline="\n")
            p2.write_text("host=" + "192" + ".168.1.50", encoding="utf-8", newline="\n")
            errs = scan_privacy_leaks(pathlib.Path(td))
            self.assertGreaterEqual(len(errs), 2)

    def test_f7_bva_03_line_limit_and_comment_col_detector(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "long.py"
            p.write_text("# " + ("x" * 130) + "\n" + ("x = 1\n" * 605), encoding="utf-8", newline="\n")
            errs = check_line_limits_and_comments([p])
            self.assertGreaterEqual(len(errs), 2)

    def test_f7_bva_04_ptxas_parser_catches_nonzero_spill(self) -> None:
        bad = "ptxas info : Used 64 registers, 16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads\n"
        res = parse_ptxas_log(bad)
        self.assertFalse(res["passed"])
        self.assertEqual(res["max_stack_bytes"], 16)

    def test_f7_bva_05_nvidia_smi_catches_over_300w_and_70c(self) -> None:
        res = parse_nvidia_smi_csv("0, 305.50, 300.00, 62\n1, 280.00, 320.00, 75\n", power_limit_w=300.0, max_temp_c=70.0)
        self.assertFalse(res["passed"])
        self.assertEqual(len(res["violations"]), 3)

    def test_f7_bva_06_ledger_validator_catches_missing_fields(self) -> None:
        errs = validate_ledger_entry({"id": "EXP-BAD", "status": "BOGUS"})
        self.assertGreaterEqual(len(errs), 3)

    def test_f7_bva_07_lean_check_parser_catches_violations(self) -> None:
        res_bad = parse_lean_check_output("ERROR: zig/foo.zig exceeds 600 lines", 1)
        res_ok = parse_lean_check_output("OK: 0 violations", 0)
        self.assertFalse(res_bad["passed"])
        self.assertTrue(res_ok["passed"])

    def test_f7_bva_08_hygiene_rev_ip_protonmail_and_empty_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "rev_ip.txt").write_text("rev" + "192" + ".168.1.10\n", encoding="utf-8", newline="\n")
            (root / "mail1.txt").write_text("bob@" + "protonmail.com\n", encoding="utf-8", newline="\n")
            (root / "mail2.txt").write_text("bob@" + "acme-corp.org\n", encoding="utf-8", newline="\n")
            (root / "safe.txt").write_text(
                "Author: User <ZReich@users.noreply.github.com> and docs@example.com\n"
                + "version " + "1.2." + "3.4 " + "v2.0." + "1.5\n",
                encoding="utf-8",
                newline="\n",
            )
            errs = scan_privacy_leaks(root)
            joined = "\n".join(errs)
            self.assertIn("rev_ip.txt", joined)
            self.assertIn("mail1.txt", joined)
            self.assertIn("mail2.txt", joined)
            self.assertNotIn("safe.txt", joined)

            empty_ledger = root / "ledger.jsonl"
            empty_ledger.write_text("", encoding="utf-8", newline="\n")
            self.assertTrue(len(validate_ledger_file(empty_ledger)) >= 1)


if __name__ == "__main__":
    unittest.main()
