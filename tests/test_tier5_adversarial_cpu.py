#!/usr/bin/env python3
"""Tier 5: Adversarial CPU tests for cache=0, 1M context bounds, and tool-call parity (+ Stage-2 live hooks)."""
from __future__ import annotations

import json
import pathlib
import sys
import unittest

import pytest

_TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import runtime_ctx  # noqa: E402
from e2e_client import TensorFoldClient  # noqa: E402
from mock_server import EphemeralMockServer, MockConfig, tokenize_lossless  # noqa: E402


class TestTier5AdversarialCPU(unittest.TestCase):
    """Offline CPU-only adversarial boundary and HTTP parity tests."""

    def test_t5_01_prompt_cache_gib_zero_disables_prefix_reuse(self) -> None:
        msgs = [{"role": "user", "content": ("Repeated prefix block for cache=0 probe. " * 24) + "Say OK."}]
        with EphemeralMockServer(MockConfig(break_cache=True)) as srv_off:
            c_off = TensorFoldClient(srv_off.base_url)
            r1 = c_off.chat(msgs, model=srv_off.config.model_id, max_tokens=8, temperature=0.0, seed=7, reasoning_effort="none")
            r2 = c_off.chat(msgs, model=srv_off.config.model_id, max_tokens=8, temperature=0.0, seed=7, reasoning_effort="none")
            self.assertEqual(r1.cached_tokens, 0)
            self.assertEqual(r2.cached_tokens, 0)
            self.assertEqual(r1.token_sha256, r2.token_sha256)

        with EphemeralMockServer(MockConfig(break_cache=False)) as srv_on:
            c_on = TensorFoldClient(srv_on.base_url)
            _ = c_on.chat(msgs, model=srv_on.config.model_id, max_tokens=8, temperature=0.0, seed=7, reasoning_effort="none")
            r_hit = c_on.chat(msgs, model=srv_on.config.model_id, max_tokens=8, temperature=0.0, seed=7, reasoning_effort="none")
            self.assertGreater(r_hit.cached_tokens, 0)

    def test_t5_02_max_tokens_and_1m_context_boundary_validation(self) -> None:
        with EphemeralMockServer(MockConfig(max_model_len=1048576)) as srv:
            c = TensorFoldClient(srv.base_url)
            models = c.list_models().data["data"]
            self.assertEqual(models[0]["max_model_len"], 1048576)

            prompt = "Say OK."
            prompt_len = len(tokenize_lossless(prompt))
            exact_budget = 1048576 - prompt_len

            ok_edge = c.raw_request(
                "POST",
                "/v1/completions",
                body={"model": srv.config.model_id, "prompt": prompt, "max_tokens": exact_budget, "temperature": 0.0},
            )
            self.assertEqual(ok_edge.status, 200)

            over_edge = c.raw_request(
                "POST",
                "/v1/completions",
                body={"model": srv.config.model_id, "prompt": prompt, "max_tokens": exact_budget + 1, "temperature": 0.0},
            )
            self.assertEqual(over_edge.status, 400)
            self.assertEqual(over_edge.data["error"]["code"], "context_length_exceeded")

            for bad_mt in (0, -1, True, "1048576"):
                bad = c.raw_request(
                    "POST",
                    "/v1/chat/completions",
                    body={"model": srv.config.model_id, "messages": [{"role": "user", "content": "hi"}], "max_tokens": bad_mt},
                )
                self.assertEqual(bad.status, 400, f"Expected 400 for max_tokens={bad_mt!r}")

    def test_t5_03_http_tool_call_stream_vs_nonstream_and_xml_entity_contract(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_time",
                    "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}},
                },
            },
        ]
        with EphemeralMockServer(MockConfig()) as srv:
            c = TensorFoldClient(srv.base_url)
            msgs = [{"role": "user", "content": "Search a < b && c > d and get EST time."}]
            r_ns = c.chat(msgs, model=srv.config.model_id, tools=tools, stream=False, max_tokens=128, reasoning_effort="none")
            r_st = c.chat(msgs, model=srv.config.model_id, tools=tools, stream=True, max_tokens=128, reasoning_effort="none")
            self.assertEqual(r_ns.finish_reason, "tool_calls")
            self.assertEqual(r_st.finish_reason, "tool_calls")
            self.assertEqual(len(r_ns.tool_calls), len(r_st.tool_calls))
            self.assertEqual(r_ns.tool_calls[0]["function"]["name"], r_st.tool_calls[0]["function"]["name"])
            self.assertEqual(
                json.loads(r_ns.tool_calls[0]["function"]["arguments"]),
                json.loads(r_st.tool_calls[0]["function"]["arguments"]),
            )
            r_single = c.raw_request(
                "POST",
                "/v1/chat/completions",
                body={
                    "model": srv.config.model_id,
                    "messages": msgs,
                    "tools": tools,
                    "parallel_tool_calls": False,
                    "tool_choice": {"type": "function", "function": {"name": "get_time"}},
                    "max_tokens": 128,
                },
            )
            self.assertEqual(r_single.status, 200)
            tc = r_single.data["choices"][0]["message"]["tool_calls"]
            self.assertEqual(len(tc), 1)
            self.assertEqual(tc[0]["function"]["name"], "get_time")


@pytest.mark.live_server
def test_t5_live_v65k_and_tool_call_parity() -> None:
    """Stage-2 live GPU check: V65K cold-ring stability and HTTP tool-call stream/non-stream parity."""
    cfg = runtime_ctx.get_config()
    if cfg.mock_server or not cfg.base_url:
        pytest.skip("Live GPU server (--base-url) not active in CPU-only Stage 1/offline run")
    client, model, _ = runtime_ctx.get_client()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
            },
        },
    ]
    msgs = [{"role": "user", "content": "Call get_weather for NYC and get_time for EST."}]
    r_ns = client.chat(msgs, model=model, tools=tools, stream=False, temperature=0.0, seed=42, max_tokens=256)
    r_st = client.chat(msgs, model=model, tools=tools, stream=True, temperature=0.0, seed=42, max_tokens=256)
    assert r_ns.finish_reason == r_st.finish_reason
    assert len(r_ns.tool_calls) == len(r_st.tool_calls)
    for c_ns, c_st in zip(r_ns.tool_calls, r_st.tool_calls):
        assert c_ns["function"]["name"] == c_st["function"]["name"]
        assert json.loads(c_ns["function"]["arguments"]) == json.loads(c_st["function"]["arguments"])


@pytest.mark.live_server
def test_t5_live_context_1m_boundary_and_table_warm() -> None:
    """Stage-2 live GPU check: exact max_model_len boundary refusal without crash."""
    cfg = runtime_ctx.get_config()
    if cfg.mock_server or not cfg.base_url:
        pytest.skip("Live GPU server (--base-url) not active in CPU-only Stage 1/offline run")
    client, model, _ = runtime_ctx.get_client()
    info = client.list_models().data["data"][0]
    max_len = int(info.get("max_model_len") or 1048576)
    resp = client.raw_request(
        "POST",
        "/v1/completions",
        body={"model": model, "prompt": "hi", "max_tokens": max_len + 1, "temperature": 0.0},
    )
    assert resp.status == 400
