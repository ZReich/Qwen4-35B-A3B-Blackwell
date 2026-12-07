#!/usr/bin/env python3
"""In-process loopback EphemeralMockServer implementing TensorFold OpenAI/SSE/error contracts."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from mock_answers import generate_answer

ALLOWED_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}


@dataclasses.dataclass
class MockConfig:
    model_id: str = "mock-qwen4-35b-a3b-fp8"
    max_model_len: int = 1048576
    platform: str = "sm120"
    api_key: str = ""
    reject_stream_options: bool = False
    force_draining: bool = False
    force_unavailable: bool = False
    force_rate_limit: bool = False
    force_midstream_error: bool = False
    break_determinism: bool = False
    break_draft_flag: bool = False
    break_cache: bool = False
    break_quality: bool = False
    break_code_only: bool = False
    speed_scale: float = 1.0


def tokenize_lossless(text: str) -> list[int]:
    """Lossless deterministic UTF-8 3-byte-per-token encoder (safe in 28 bits + 2-bit len)."""
    if not text:
        return []
    raw = text.encode("utf-8")
    out: list[int] = []
    for i in range(0, len(raw), 3):
        chunk = raw[i:i + 3]
        out.append((len(chunk) << 24) | int.from_bytes(chunk, "big"))
    return out


def detokenize_lossless(tokens: list[int]) -> str:
    buf = bytearray()
    for tok in tokens:
        ln = (tok >> 24) & 0x3
        if ln == 0 or ln > 3:
            continue
        val = tok & 0xFFFFFF
        buf.extend(val.to_bytes(ln, "big"))
    return buf.decode("utf-8", errors="replace")


class _PrefixCache:
    """Fast block-16 prefix cache tracking longest matching token prefix."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._prefixes: set[bytes] = set()

    def match_and_insert(self, tokens: list[int]) -> int:
        if len(tokens) < 16:
            return 0
        block_size = 16
        n_blocks = len(tokens) // block_size
        matched = 0
        h = hashlib.sha256()
        keys: list[bytes] = []
        for b in range(n_blocks):
            sl = tokens[b * block_size:(b + 1) * block_size]
            h.update(b",".join(str(x).encode("ascii") for x in sl))
            key = h.digest()
            keys.append(key)
        with self._lock:
            for idx, key in enumerate(keys):
                if key in self._prefixes:
                    matched = (idx + 1) * block_size
                else:
                    break
            for key in keys:
                self._prefixes.add(key)
        return matched


class _MockState:
    def __init__(self, config: MockConfig) -> None:
        self.config = config
        self.cache = _PrefixCache()
        self.call_counter = 0
        self.lock = threading.Lock()


def _format_messages(messages: list[dict[str, Any]], thinking: bool) -> str:
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n" + ("<think>\n" if thinking else ""))
    return "\n".join(parts)


class _MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: _MockState

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _check_auth(self) -> bool:
        expected = self.state.config.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {expected}":
            return True
        self._send_err(401, "Invalid API key", "authentication_error", "invalid_api_key")
        return False

    def _send_json(self, code: int, payload: Any, extra_headers: dict[str, str] | None = None) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _send_err(
        self,
        code: int,
        msg: str,
        err_type: str = "invalid_request_error",
        err_code: str = "invalid_request",
        param: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        err_obj: dict[str, Any] = {"message": msg, "type": err_type, "code": err_code}
        if param is not None:
            err_obj["param"] = param
        self._send_json(code, {"error": err_obj}, extra_headers=extra_headers)

    def _read_json_body(self) -> dict[str, Any] | None:
        if "Content-Length" in self.headers and "Transfer-Encoding" in self.headers:
            self._send_err(400, "Cannot combine Content-Length and Transfer-Encoding")
            return None
        length = int(self.headers.get("Content-Length", "0"))
        if length > 32 * 1024 * 1024:
            self._send_err(400, "Request body exceeds 32 MiB limit")
            return None
        raw = self.rfile.read(length) if length > 0 else b""
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_err(400, f"Malformed JSON: {exc}")
            return None
        if not isinstance(obj, dict):
            self._send_err(400, "Request body must be a JSON object")
            return None
        return obj

    def _model_entry(self) -> dict[str, Any]:
        cfg = self.state.config
        return {
            "id": cfg.model_id,
            "object": "model",
            "created": 1764900000,
            "owned_by": "tensorfold",
            "context_length": cfg.max_model_len,
            "max_model_len": cfg.max_model_len,
            "capabilities": {
                "thinking_switch": True,
                "thinking_applicable": True,
                "limits": {"max_tokens": cfg.max_model_len},
            },
            "reasoning": {
                "default_enabled": True,
                "default_effort": "medium",
                "supported_efforts": sorted(ALLOWED_EFFORTS),
            },
            "input_types": ["text"],
        }

    def do_GET(self) -> None:  # noqa: N802
        cfg = self.state.config
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path in ("/", "/health"):
            if cfg.force_draining:
                self._send_json(503, {"status": "draining", "requests_in_progress": 1}, {"Retry-After": "30"})
                return
            if cfg.force_unavailable:
                self._send_json(503, {"status": "unavailable", "error": "mock unavailable"})
                return
            if cfg.api_key:
                self._send_json(200, {"status": "ok"})
                return
            self._send_json(200, {
                "status": "ok",
                "model": cfg.model_id,
                "model_ids": [cfg.model_id],
                "max_batch_size": 8,
                "policy": "exact",
                "warming": False,
                "memory": {"active": 35000000000, "cache": 1000000000, "peak": 36000000000},
                "live": 0,
                "version": "mock-0.1.0",
                "backend": "cuda",
                "device": cfg.platform,
            })
            return

        if not self._check_auth():
            return
        if path in ("/v1/models", "/models"):
            self._send_json(200, {"object": "list", "data": [self._model_entry()]})
            return
        if path.startswith("/v1/models/") or path.startswith("/models/"):
            mid = path.split("/")[-1]
            if mid == cfg.model_id:
                self._send_json(200, self._model_entry())
            else:
                self._send_err(404, f"Model '{mid}' not found", param="model", err_code="model_not_found")
            return
        self._send_err(404, f"Unknown endpoint: {path}", err_code="unknown_route")

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_auth():
            return
        path = self.path.split("?", 1)[0].rstrip("/")
        body = self._read_json_body()
        if body is None:
            return
        if path in ("/tokenize", "/v1/tokenize"):
            self._handle_tokenize(body)
        elif path in ("/detokenize", "/v1/detokenize"):
            toks = body.get("tokens")
            if not isinstance(toks, list) or not all(isinstance(x, int) for x in toks):
                self._send_err(400, "tokens must be a list of integers", param="tokens")
                return
            self._send_json(200, {"prompt": detokenize_lossless(toks)})
        elif path in ("/apply-template", "/v1/apply-template"):
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                self._send_err(400, "messages must be a non-empty list", param="messages")
                return
            eff = _resolve_effort(body)
            self._send_json(200, {"prompt": _format_messages(msgs, eff != "none")})
        elif path in ("/v1/chat/completions", "/chat/completions"):
            self._handle_generation(body, is_chat=True)
        elif path in ("/v1/completions", "/completions"):
            self._handle_generation(body, is_chat=False)
        else:
            self._send_err(404, f"Unknown endpoint: {path}", err_code="unknown_route")

    def _unsupported_method(self) -> None:
        self._send_err(501, "HTTP method not implemented", err_code="unimplemented")

    do_PUT = _unsupported_method  # noqa: N815
    do_DELETE = _unsupported_method  # noqa: N815
    do_PATCH = _unsupported_method  # noqa: N815

    def _handle_tokenize(self, body: dict[str, Any]) -> None:
        if "messages" in body:
            msgs = body["messages"]
            if not isinstance(msgs, list):
                self._send_err(400, "messages must be a list", param="messages")
                return
            text = _format_messages(msgs, _resolve_effort(body) != "none")
        else:
            text = str(body.get("prompt", ""))
        toks = tokenize_lossless(text)
        if body.get("add_special_tokens"):
            toks = [248044] + toks
        out: dict[str, Any] = {"count": len(toks), "max_model_len": self.state.config.max_model_len, "tokens": toks}
        if body.get("return_token_strs"):
            out["token_strs"] = [str(t) for t in toks]
        self._send_json(200, out)

    def _validate_gen_body(self, body: dict[str, Any], is_chat: bool) -> str | None:
        cfg = self.state.config
        if cfg.reject_stream_options and "stream_options" in body:
            self._send_err(400, "stream_options is unsupported", param="stream_options")
            return None
        if is_chat:
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                self._send_err(400, "messages must be a non-empty list", param="messages")
                return None
            for m in msgs:
                if isinstance(m, dict) and isinstance(m.get("content"), list):
                    for part in m["content"]:
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            self._send_err(400, "image_url not supported on text-only mock", param="messages")
                            return None
        else:
            if "prompt" not in body or body["prompt"] is None:
                self._send_err(400, "prompt is required", param="prompt")
                return None
        min_p = body.get("min_p")
        if min_p is not None and (not isinstance(min_p, (int, float)) or min_p < 0.0 or min_p > 1.0):
            self._send_err(400, "min_p must be in [0, 1]", param="min_p")
            return None
        for pkey in ("presence_penalty", "frequency_penalty"):
            pv = body.get(pkey)
            if pv is not None and (not isinstance(pv, (int, float)) or pv < -2.0 or pv > 2.0):
                self._send_err(400, f"{pkey} must be in [-2, 2]", param=pkey)
                return None
        n_val = body.get("n", 1)
        if not isinstance(n_val, int) or n_val < 1 or n_val > 16:
            self._send_err(400, "n must be an integer in [1, 16]", param="n")
            return None
        if body.get("top_logprobs") is not None:
            tl = body["top_logprobs"]
            if not isinstance(tl, int) or tl < 0 or tl > 20 or not body.get("logprobs"):
                self._send_err(400, "top_logprobs requires logprobs=true and 0..20", param="top_logprobs")
                return None
        tools = body.get("tools")
        tc = body.get("tool_choice")
        if tc == "required" and not tools:
            self._send_err(400, "tool_choice='required' requires tools", param="tool_choice")
            return None
        if isinstance(tc, dict) and tc.get("type") == "function":
            want = (tc.get("function") or {}).get("name")
            names = {(t.get("function") or {}).get("name") for t in (tools or [])}
            if want not in names:
                self._send_err(400, f"Unknown tool_choice function {want!r}", param="tool_choice")
                return None
        eff = _resolve_effort(body, validate=True)
        if eff is None:
            self._send_err(400, "Invalid reasoning_effort", param="reasoning_effort")
            return None
        return eff

    def _handle_generation(self, body: dict[str, Any], *, is_chat: bool) -> None:
        cfg = self.state.config
        if cfg.force_rate_limit:
            self._send_err(429, "Max inflight exceeded", "rate_limit_error", "max_inflight_exceeded", extra_headers={"Retry-After": "1"})
            return
        eff = self._validate_gen_body(body, is_chat)
        if eff is None:
            return

        if is_chat:
            prompt_fmt = _format_messages(body["messages"], eff != "none")
            user_text = "\n".join(str(m.get("content", "")) for m in body["messages"] if isinstance(m, dict))
        else:
            p = body["prompt"]
            if isinstance(p, list) and p and isinstance(p[0], int):
                prompt_fmt = detokenize_lossless(p)
            elif isinstance(p, list):
                prompt_fmt = "\n".join(str(x) for x in p)
            else:
                prompt_fmt = str(p)
            user_text = prompt_fmt

        prompt_toks = tokenize_lossless(prompt_fmt)
        raw_max_toks = body.get("max_tokens", body.get("max_completion_tokens", 256))
        try:
            max_toks = int(raw_max_toks)
        except (TypeError, ValueError):
            self._send_err(400, "max_tokens must be an integer", param="max_tokens")
            return
        if isinstance(raw_max_toks, bool) or max_toks < 1:
            self._send_err(400, "max_tokens must be >= 1", param="max_tokens")
            return
        if len(prompt_toks) + max_toks > cfg.max_model_len:
            self._send_err(400, "Context length exceeded", param=("messages" if is_chat else "prompt"), err_code="context_length_exceeded")
            return

        cached = 0 if cfg.break_cache else self.state.cache.match_and_insert(prompt_toks)
        seed = int(body.get("seed", 0) or 0)
        temp = float(body.get("temperature", 0.0))
        draft_req = bool(body.get("draft", True))
        content, tool_calls = generate_answer(user_text, max_toks, seed, temp, body.get("tools"), body.get("tool_choice"))
        if cfg.break_quality and ("FINAL:" in user_text or "\\boxed{}" in user_text or "```python```" in user_text):
            content = "BROKEN_CANDIDATE_OUTPUT"
        elif cfg.break_code_only and ("covered_at_least_k" in user_text or "eval_expr" in user_text):
            if "eval_expr" in user_text:
                content = "```python\ndef eval_expr(s): return 0\n```"
            else:
                content = "```python\ndef covered_at_least_k(intervals, k): return -1\n```"

        with self.state.lock:
            self.state.call_counter += 1
            call_id = self.state.call_counter
        if cfg.break_determinism:
            content = f"[nonce={call_id}] {content}"

        reasoning = ""
        reason_ids: list[int] = []
        if is_chat and eff != "none" and not tool_calls:
            raw_reason = f"Thinking ({eff}): verified constraints cleanly."
            reason_ids = tokenize_lossless(raw_reason)[:max_toks]
            reasoning = detokenize_lossless(reason_ids)
        rem_toks = max(0, max_toks - len(reason_ids))
        if tool_calls:
            tc_ids = tokenize_lossless(json.dumps(tool_calls))[:max(1, rem_toks)]
            comp_ids = (reason_ids + tc_ids)[:max_toks] or [1]
        else:
            content_ids = tokenize_lossless(content)[:rem_toks] if rem_toks > 0 else []
            content = detokenize_lossless(content_ids) if rem_toks > 0 else ""
            comp_ids = (reason_ids + content_ids)[:max_toks] or [1]
        if cfg.break_determinism:
            comp_ids = list(comp_ids)
            comp_ids[-1] = comp_ids[-1] ^ ((call_id & 0xFFFF) + 1)
        token_sha256 = hashlib.sha256(json.dumps(comp_ids, separators=(",", ":")).encode("utf-8")).hexdigest()
        reason_toks = len(reason_ids) if reasoning else 0

        # Scale simulated latency cleanly above OS timer resolution for deterministic A-B-B-A ordering.
        eff_prompt = max(1, len(prompt_toks) - cached)
        prefill_s = min(0.015, 0.0005 + eff_prompt * 2e-7) / max(0.1, cfg.speed_scale)
        decode_s = (0.032 + min(0.012, len(comp_ids) * 1.5e-4)) / max(0.1, cfg.speed_scale)
        time.sleep(prefill_s + decode_s)

        tf_meta: dict[str, Any] = {
            "token_sha": token_sha256[:12],
            "token_sha256": token_sha256,
            "drafts": (not draft_req) if cfg.break_draft_flag else draft_req,
            "prefill_seconds": round(prefill_s, 6),
            "tokens_per_second": round(len(comp_ids) / max(1e-4, decode_s), 2),
        }
        if body.get("return_token_ids"):
            tf_meta["token_ids"] = comp_ids
        spec_meta = {"drafted": len(comp_ids) if draft_req else 0, "accepted": len(comp_ids) if draft_req else 0}
        usage = {
            "prompt_tokens": len(prompt_toks),
            "completion_tokens": len(comp_ids),
            "total_tokens": len(prompt_toks) + len(comp_ids),
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": reason_toks},
        }
        finish_reason = "tool_calls" if tool_calls else ("length" if len(comp_ids) >= max_toks and body.get("ignore_eos") else "stop")

        if not body.get("stream"):
            choice: dict[str, Any] = {"index": 0, "finish_reason": finish_reason}
            if is_chat:
                msg_out: dict[str, Any] = {"role": "assistant", "content": content if not tool_calls else None}
                if reasoning:
                    msg_out["reasoning_content"] = reasoning
                if tool_calls:
                    msg_out["tool_calls"] = tool_calls
                choice["message"] = msg_out
            else:
                choice["text"] = content
            self._send_json(200, {
                "id": f"{'chatcmpl' if is_chat else 'cmpl'}-mock-{call_id}",
                "object": "chat.completion" if is_chat else "text_completion",
                "created": 1764900000,
                "model": body.get("model") or cfg.model_id,
                "choices": [choice],
                "usage": usage,
                "exact_mode": "exact",
                "tensorfold": tf_meta,
                "speculative": spec_meta,
            })
            return

        try:
            self._send_sse(body, is_chat, call_id, content, reasoning, tool_calls, finish_reason, usage, tf_meta, spec_meta)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return

    def _send_sse(
        self,
        body: dict[str, Any],
        is_chat: bool,
        call_id: int,
        content: str,
        reasoning: str,
        tool_calls: list[dict[str, Any]],
        finish_reason: str,
        usage: dict[str, Any],
        tf_meta: dict[str, Any],
        spec_meta: dict[str, Any],
    ) -> None:
        cfg = self.state.config
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        model = body.get("model") or cfg.model_id
        cid = f"{'chatcmpl' if is_chat else 'cmpl'}-mock-{call_id}"
        obj = "chat.completion.chunk" if is_chat else "text_completion"

        def emit(payload: dict[str, Any]) -> None:
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
            self.wfile.flush()

        if cfg.force_midstream_error:
            emit({"error": {"message": "Simulated mid-stream error", "type": "server_error"}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        self.wfile.write(b": keepalive\n\n")
        if is_chat and not tool_calls:
            emit({"id": cid, "object": obj, "model": model, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
        if is_chat and reasoning:
            emit({"id": cid, "object": obj, "model": model, "choices": [{"index": 0, "delta": {"reasoning_content": reasoning}, "finish_reason": None}]})
        if is_chat and tool_calls:
            for idx, tc in enumerate(tool_calls):
                emit({"id": cid, "object": obj, "model": model, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": idx, **tc}]}, "finish_reason": None}]})
        elif content:
            pieces = re.findall(r"\S+\s*|\n+", content) or [content]
            for piece in pieces:
                delta = {"delta": {"content": piece}} if is_chat else {"text": piece}
                emit({"id": cid, "object": obj, "model": model, "choices": [{"index": 0, **delta, "finish_reason": None}]})
        emit({
            "id": cid,
            "object": obj,
            "model": model,
            "choices": [{"index": 0, "delta": {} if is_chat else None, "finish_reason": finish_reason}],
            "exact_mode": "exact",
            "tensorfold": tf_meta,
            "speculative": spec_meta,
        })
        if (body.get("stream_options") or {}).get("include_usage"):
            emit({"id": cid, "object": obj, "model": model, "choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def _resolve_effort(body: dict[str, Any], *, validate: bool = False) -> str | None:
    ctk = body.get("chat_template_kwargs") or {}
    eff = body.get("reasoning_effort") or ctk.get("reasoning_effort")
    if eff is not None:
        eff_s = str(eff).lower()
        if validate and eff_s not in ALLOWED_EFFORTS:
            return None
        return eff_s
    if (
        ctk.get("enable_thinking") is False
        or ctk.get("thinking") is False
        or body.get("enable_thinking") is False
        or body.get("thinking") is False
    ):
        return "none"
    return "medium"


class EphemeralMockServer:
    """Context manager running TensorFold-compatible mock HTTP/SSE server on 127.0.0.1:0."""

    def __init__(self, config: MockConfig | None = None) -> None:
        self.config = config or MockConfig()
        state = _MockState(self.config)
        handler_cls = type("_BoundMockHandler", (_MockHandler,), {"state": state})
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def v1_url(self) -> str:
        return f"{self.base_url}/v1"

    def __enter__(self) -> "EphemeralMockServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)
