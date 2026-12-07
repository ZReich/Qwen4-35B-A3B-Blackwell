#!/usr/bin/env python3
"""Tier 3: Pairwise cross-feature combination tests (12 tests)."""
from __future__ import annotations

import concurrent.futures
import json
import pathlib
import sys
import unittest

_TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import runtime_ctx  # noqa: E402
from e2e_client import TensorFoldClient, normalize_base_url  # noqa: E402
from hygiene import run_roofline_check  # noqa: E402
from mock_server import EphemeralMockServer, MockConfig  # noqa: E402
from suites.agentic_copy import run_agentic_copy_suite  # noqa: E402
from suites.decode_prefill import run_prompt_reuse  # noqa: E402
from suites.needle import run_needle_test  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestTier3Combinations(unittest.TestCase):
    client: TensorFoldClient
    model: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.client, cls.model, cls.cfg = runtime_ctx.get_client()

    def test_comb_01_stream_plus_draft_false_plus_return_token_ids(self) -> None:
        r = self.client.chat(
            [{"role": "user", "content": "Say OK."}],
            model=self.model,
            stream=True,
            draft=False,
            return_token_ids=True,
            reasoning_effort="none",
        )
        self.assertFalse(r.drafts)
        self.assertEqual(r.speculative_drafted, 0)
        self.assertEqual(len(r.token_ids or []), r.completion_tokens)

    def test_comb_02_stream_vs_nonstream_with_thinking_enabled(self) -> None:
        msgs = [{"role": "user", "content": "Say OK."}]
        r_ns = self.client.chat(msgs, model=self.model, stream=False, reasoning_effort="high", seed=12, draft=True)
        r_st = self.client.chat(msgs, model=self.model, stream=True, reasoning_effort="high", seed=12, draft=True)
        self.assertEqual(r_ns.token_sha256, r_st.token_sha256)
        self.assertEqual(r_ns.reasoning_content, r_st.reasoning_content)
        self.assertGreater(r_st.reasoning_tokens, 0)

    def test_comb_03_tools_plus_sse_streaming_plus_required_choice(self) -> None:
        tools = [{
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
            },
        }]
        r = self.client.chat(
            [{"role": "user", "content": "Write a 1-line Python function add(a, b) to src/helper.py."}],
            model=self.model,
            tools=tools,
            tool_choice="required",
            stream=True,
            max_tokens=256,
            reasoning_effort="none",
        )
        self.assertEqual(r.finish_reason, "tool_calls")
        self.assertEqual(len(r.tool_calls), 1)
        args = json.loads(r.tool_calls[0]["function"]["arguments"])
        self.assertIn("path", args)

    def test_comb_04_seeded_sampling_ignore_eos_budget_stop(self) -> None:
        msgs = [{"role": "user", "content": "Generate tokens."}]
        r1 = self.client.chat(msgs, model=self.model, max_tokens=16, temperature=0.8, top_p=0.95, top_k=20, seed=101, ignore_eos=True, reasoning_effort="none")
        r2 = self.client.chat(msgs, model=self.model, max_tokens=16, temperature=0.8, top_p=0.95, top_k=20, seed=102, ignore_eos=True, reasoning_effort="none")
        self.assertEqual(r1.completion_tokens, 16)
        self.assertEqual(r1.finish_reason, "length")
        self.assertNotEqual(r1.token_sha256, r2.token_sha256)

    def test_comb_05_concurrent_streams_plus_draft_true_plus_cache(self) -> None:
        msgs = [{"role": "user", "content": ("Shared context block. " * 25) + "\nSay OK."}]
        self.client.chat(msgs, model=self.model, max_tokens=8, temperature=0.0, seed=7, draft=True, reasoning_effort="none")
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [
                ex.submit(self.client.chat, msgs, model=self.model, max_tokens=8, temperature=0.0, seed=7, draft=True, reasoning_effort="none")
                for _ in range(3)
            ]
            reps = [f.result() for f in futs]
        self.assertTrue(all(r.cached_tokens > 0 for r in reps))
        self.assertEqual(len({r.token_sha256 for r in reps}), 1)

    def test_comb_06_completions_token_ids_plus_detokenize_parity(self) -> None:
        prompt_text = self.client.apply_template([{"role": "user", "content": "Say OK."}], reasoning_effort="none")["prompt"]
        toks = self.client.tokenize(prompt=prompt_text, add_special_tokens=False)["tokens"]
        r = self.client.completions(toks, model=self.model, max_tokens=16, temperature=0.0, seed=9, return_token_ids=True)
        self.assertEqual(r.content.strip().rstrip("."), "OK")
        self.assertEqual(self.client.detokenize(toks)["prompt"], prompt_text)

    def test_comb_07_agentic_copy_plus_thinking_off_plus_draft_true(self) -> None:
        res = run_agentic_copy_suite(self.client, self.model, reps=1, reasoning_effort="none", draft=True)
        self.assertTrue(res["all_valid"])
        self.assertGreater(res["GEO_ALL"], 0.0)

    def test_comb_08_needle_plus_prefix_reuse_plus_depth_half(self) -> None:
        res = run_needle_test(self.client, self.model, 8192, depth=0.5, turn2_cached=True)
        self.assertTrue(res["passed"])
        self.assertGreater(res["turn2_reuse_ratio"], 0.85)

    def test_comb_09_url_v1_normalization_plus_auth_plus_stream_fallback(self) -> None:
        with EphemeralMockServer(MockConfig(api_key="k123", reject_stream_options=True)) as srv:
            c = TensorFoldClient(normalize_base_url(srv.v1_url) + "/v1/", api_key="k123")
            r = c.chat([{"role": "user", "content": "Say OK."}], model=srv.config.model_id, stream=True)
            self.assertTrue(r.used_stream_fallback)
            self.assertEqual(r.content.strip(), "OK")

    def test_comb_10_prefix_reuse_with_interleaved_other_and_long_turn(self) -> None:
        res = run_prompt_reuse(self.client, self.model, prefix_tokens=1024, turns=4, interleave_other=True, min_reuse=0.90)
        self.assertTrue(res["passed"])
        self.assertEqual(len(res["turn_ratios"]), 4)

    def test_comb_11_apply_template_matches_tokenize_messages(self) -> None:
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
        tmpl = self.client.apply_template(msgs, reasoning_effort="none")["prompt"]
        t_raw = self.client.tokenize(prompt=tmpl, add_special_tokens=False)["tokens"]
        t_msg = self.client.tokenize(messages=msgs, reasoning_effort="none", add_special_tokens=False)["tokens"]
        self.assertEqual(t_raw, t_msg)

    def test_comb_12_roofline_with_kv_and_gdn_state_bpp(self) -> None:
        roofline_py = REPO_ROOT / "scripts" / "roofline.py"
        cfg_json = REPO_ROOT / "configs" / "qwen4_35b_a3b_fp8_config.json"
        if not roofline_py.is_file() or not cfg_json.is_file():
            self.skipTest("roofline.py or qwen4 config not found")
        res = run_roofline_check(roofline_py, cfg_json, "sm121")
        self.assertEqual(res["l_gdn"], 30)
        self.assertEqual(res["l_qsa"], 10)
        self.assertGreater(res["prefill_16k_tok_s"], res["prefill_128k_tok_s"])


if __name__ == "__main__":
    unittest.main()
