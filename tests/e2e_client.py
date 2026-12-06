#!/usr/bin/env python3
"""Zero-dependency stdlib HTTP/SSE/telemetry client for TensorFold OpenAI endpoints."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any


def normalize_base_url(url: str) -> str:
    """Normalize endpoint URL by stripping trailing slashes and optional /v1 suffix."""
    cleaned = (url or "").strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned


def sha256_prefix(text: str, length: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


@dataclasses.dataclass
class E2EConfig:
    base_url: str = "http://127.0.0.1:8881"
    candidate_url: str = "http://127.0.0.1:8882"
    fresh_url: str = ""
    model: str = ""
    api_key: str = ""
    platform: str = "mock"
    power_limit_w: float = 300.0
    max_context: int = 0
    ssh_host: str = ""
    mock_server: bool = True

    @classmethod
    def from_env(cls) -> "E2EConfig":
        env_url = os.environ.get("TF_E2E_URL", "")
        env_mock = os.environ.get("TF_E2E_MOCK", "")
        use_mock = env_mock == "1" or (not env_url and env_mock != "0")
        return cls(
            base_url=normalize_base_url(env_url or "http://127.0.0.1:8881"),
            candidate_url=normalize_base_url(os.environ.get("TF_E2E_CANDIDATE_URL", "http://127.0.0.1:8882")),
            fresh_url=normalize_base_url(os.environ.get("TF_E2E_FRESH_URL", "")),
            model=os.environ.get("TF_E2E_MODEL", ""),
            api_key=os.environ.get("TF_E2E_API_KEY", os.environ.get("OPENAI_API_KEY", "")),
            platform=os.environ.get("TF_E2E_PLATFORM", "mock" if use_mock else "sm120"),
            power_limit_w=float(os.environ.get("TF_E2E_POWER_LIMIT_W", "300.0")),
            max_context=int(os.environ.get("TF_E2E_MAX_CONTEXT", "0")),
            ssh_host=os.environ.get("TF_E2E_SSH_HOST", ""),
            mock_server=use_mock,
        )


@dataclasses.dataclass
class HttpResponse:
    status: int
    headers: dict[str, str]
    body_bytes: bytes
    data: Any = None
    elapsed_s: float = 0.0


@dataclasses.dataclass
class ChatReply:
    content: str
    reasoning_content: str
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    token_sha: str
    token_sha256: str
    token_ids: list[int] | None
    drafts: bool | None
    speculative_drafted: int | None
    speculative_accepted: int | None
    prefill_seconds: float | None
    tokens_per_second: float | None
    ttft_s: float
    wall_s: float
    sse_events: int
    used_stream_fallback: bool
    raw: dict[str, Any]

    @property
    def text_sha(self) -> str:
        joined = self.content + "\x00" + self.reasoning_content + "\x00" + json.dumps(self.tool_calls, sort_keys=True)
        return sha256_prefix(joined, 12)


class ClientHTTPError(RuntimeError):
    def __init__(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self.body = body
        self.headers = headers or {}
        super().__init__(f"HTTP {status}: {body}")


class TensorFoldClient:
    """Stdlib OpenAI-compatible HTTP/SSE client with TensorFold metadata parsing."""

    def __init__(self, base_url: str, api_key: str = "", timeout: float = 180.0) -> None:
        self.base_url = normalize_base_url(base_url)
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def raw_request(
        self,
        method: str,
        path: str,
        body: Any = None,
        raw_bytes: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> HttpResponse:
        full_path = path if path.startswith("/") else f"/{path}"
        url = f"{self.base_url}{full_path}"
        payload = raw_bytes
        if payload is None and body is not None:
            payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=self._headers(headers), method=method)
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
                dt = time.perf_counter() - t0
                parsed = _safe_json(raw)
                return HttpResponse(resp.status, dict(resp.headers.items()), raw, parsed, dt)
        except urllib.error.HTTPError as err:
            raw = err.read()
            dt = time.perf_counter() - t0
            parsed = _safe_json(raw)
            return HttpResponse(err.code, dict(err.headers.items()), raw, parsed, dt)

    def health(self) -> HttpResponse:
        return self.raw_request("GET", "/health")

    def list_models(self) -> HttpResponse:
        return self.raw_request("GET", "/v1/models")

    def get_model(self, model_id: str) -> HttpResponse:
        return self.raw_request("GET", f"/v1/models/{model_id}")

    def discover_model(self) -> tuple[str, dict[str, Any]]:
        resp = self.list_models()
        if resp.status != 200 or not isinstance(resp.data, dict):
            raise ClientHTTPError(resp.status, resp.data, resp.headers)
        items = resp.data.get("data") or []
        if not items:
            raise RuntimeError("GET /v1/models returned empty model list")
        first = items[0]
        return str(first["id"]), first

    def tokenize(
        self,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        add_special_tokens: bool = False,
        return_token_strs: bool = False,
        chat_template_kwargs: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"add_special_tokens": add_special_tokens}
        if messages is not None:
            body["messages"] = messages
        else:
            body["prompt"] = prompt or ""
        if return_token_strs:
            body["return_token_strs"] = True
        if chat_template_kwargs is not None:
            body["chat_template_kwargs"] = chat_template_kwargs
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        resp = self.raw_request("POST", "/tokenize", body=body)
        if resp.status != 200:
            raise ClientHTTPError(resp.status, resp.data, resp.headers)
        return resp.data

    def detokenize(self, tokens: list[int]) -> dict[str, Any]:
        resp = self.raw_request("POST", "/detokenize", body={"tokens": tokens})
        if resp.status != 200:
            raise ClientHTTPError(resp.status, resp.data, resp.headers)
        return resp.data

    def apply_template(
        self,
        messages: list[dict[str, Any]],
        chat_template_kwargs: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"messages": messages}
        if chat_template_kwargs is not None:
            body["chat_template_kwargs"] = chat_template_kwargs
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
        if tools is not None:
            body["tools"] = tools
        resp = self.raw_request("POST", "/apply-template", body=body)
        if resp.status != 200:
            raise ClientHTTPError(resp.status, resp.data, resp.headers)
        return resp.data

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str = "mock-qwen4-35b-a3b-fp8",
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        draft: bool | None = None,
        ignore_eos: bool | None = None,
        stop: str | list[str] | None = None,
        stream: bool = False,
        include_usage: bool = True,
        return_token_ids: bool = False,
        chat_template_kwargs: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        logprobs: bool | None = None,
        top_logprobs: int | None = None,
        extra: dict[str, Any] | None = None,
        stop_event: threading.Event | None = None,
    ) -> ChatReply:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream,
        }
        if top_k is not None:
            body["top_k"] = top_k
        if min_p is not None:
            body["min_p"] = min_p
        if seed is not None:
            body["seed"] = seed
        if draft is not None:
            body["draft"] = draft
        if ignore_eos is not None:
            body["ignore_eos"] = ignore_eos
        if stop is not None:
            body["stop"] = stop
        if return_token_ids:
            body["return_token_ids"] = True
        if chat_template_kwargs is not None:
            body["chat_template_kwargs"] = chat_template_kwargs
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if logprobs is not None:
            body["logprobs"] = logprobs
        if top_logprobs is not None:
            body["top_logprobs"] = top_logprobs
        if stream and include_usage:
            body["stream_options"] = {"include_usage": True}
        if extra:
            body.update(extra)

        if not stream:
            return self._post_json_reply("/v1/chat/completions", body, is_chat=True)
        return self._post_sse_reply("/v1/chat/completions", body, is_chat=True, stop_event=stop_event)

    def completions(
        self,
        prompt: str | list[int] | list[str],
        model: str = "mock-qwen4-35b-a3b-fp8",
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        seed: int | None = None,
        draft: bool | None = None,
        ignore_eos: bool | None = None,
        stop: str | list[str] | None = None,
        stream: bool = False,
        include_usage: bool = True,
        return_token_ids: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> ChatReply:
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream,
        }
        if top_k is not None:
            body["top_k"] = top_k
        if seed is not None:
            body["seed"] = seed
        if draft is not None:
            body["draft"] = draft
        if ignore_eos is not None:
            body["ignore_eos"] = ignore_eos
        if stop is not None:
            body["stop"] = stop
        if return_token_ids:
            body["return_token_ids"] = True
        if stream and include_usage:
            body["stream_options"] = {"include_usage": True}
        if extra:
            body.update(extra)
        if not stream:
            return self._post_json_reply("/v1/completions", body, is_chat=False)
        return self._post_sse_reply("/v1/completions", body, is_chat=False)

    def _post_json_reply(self, path: str, body: dict[str, Any], *, is_chat: bool) -> ChatReply:
        resp = self.raw_request("POST", path, body=body)
        if resp.status != 200 or not isinstance(resp.data, dict):
            raise ClientHTTPError(resp.status, resp.data, resp.headers)
        return _parse_json_reply(resp.data, resp.elapsed_s, is_chat=is_chat)

    def _post_sse_reply(
        self,
        path: str,
        body: dict[str, Any],
        *,
        is_chat: bool,
        stop_event: threading.Event | None = None,
    ) -> ChatReply:
        url = f"{self.base_url}{path}"
        fallback_used = False
        attempt_body = dict(body)
        for attempt in range(2):
            req = urllib.request.Request(
                url,
                data=json.dumps(attempt_body).encode("utf-8"),
                headers=self._headers(),
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if "application/json" in ctype:
                        raw = json.loads(resp.read().decode("utf-8"))
                        return _parse_json_reply(raw, time.perf_counter() - t0, is_chat=is_chat, fallback=fallback_used)
                    return _consume_sse(resp, t0, is_chat=is_chat, stop_event=stop_event, fallback=fallback_used)
            except urllib.error.HTTPError as err:
                raw_err = _safe_json(err.read())
                if attempt == 0 and err.code in (400, 422) and "stream_options" in attempt_body:
                    attempt_body.pop("stream_options", None)
                    fallback_used = True
                    continue
                raise ClientHTTPError(err.code, raw_err, dict(err.headers.items())) from err
        raise RuntimeError("SSE request failed after retry")


def _safe_json(raw: bytes) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return raw.decode("utf-8", errors="replace")


def _parse_json_reply(data: dict[str, Any], wall_s: float, *, is_chat: bool, fallback: bool = False) -> ChatReply:
    choices = data.get("choices") or [{}]
    c0 = choices[0]
    if is_chat:
        msg = c0.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tool_calls = msg.get("tool_calls") or []
    else:
        content = c0.get("text") or ""
        reasoning = ""
        tool_calls = []
    usage = data.get("usage") or {}
    pt_det = usage.get("prompt_tokens_details") or {}
    ct_det = usage.get("completion_tokens_details") or {}
    tf = data.get("tensorfold") or {}
    spec = data.get("speculative") or {}
    return ChatReply(
        content=content,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
        finish_reason=c0.get("finish_reason"),
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        cached_tokens=int(pt_det.get("cached_tokens", usage.get("cached_tokens", 0)) or 0),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        reasoning_tokens=int(ct_det.get("reasoning_tokens", 0) or 0),
        total_tokens=int(usage.get("total_tokens", 0)),
        token_sha=str(tf.get("token_sha", "")),
        token_sha256=str(tf.get("token_sha256", "")),
        token_ids=tf.get("token_ids"),
        drafts=tf.get("drafts"),
        speculative_drafted=spec.get("drafted"),
        speculative_accepted=spec.get("accepted"),
        prefill_seconds=tf.get("prefill_seconds", tf.get("prefill_s")),
        tokens_per_second=tf.get("tokens_per_second"),
        ttft_s=wall_s,
        wall_s=wall_s,
        sse_events=0,
        used_stream_fallback=fallback,
        raw=data,
    )


def _consume_sse(
    resp: Any,
    t0: float,
    *,
    is_chat: bool,
    stop_event: threading.Event | None,
    fallback: bool,
) -> ChatReply:
    content_parts: list[str] = []
    reason_parts: list[str] = []
    tool_map: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    tf: dict[str, Any] = {}
    spec: dict[str, Any] = {}
    events = 0
    ttft_s: float | None = None
    last_raw: dict[str, Any] = {}

    for raw_line in resp:
        if stop_event is not None and stop_event.is_set():
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        ev = json.loads(payload)
        events += 1
        last_raw = ev
        if "error" in ev:
            raise ClientHTTPError(400, ev)
        if ev.get("usage"):
            usage = ev["usage"]
        if ev.get("tensorfold"):
            tf = ev["tensorfold"]
        if ev.get("speculative"):
            spec = ev["speculative"]
        choices = ev.get("choices") or []
        if not choices:
            continue
        c0 = choices[0]
        if c0.get("finish_reason") is not None:
            finish_reason = c0["finish_reason"]
        if is_chat:
            delta = c0.get("delta") or {}
            if delta.get("content"):
                if ttft_s is None:
                    ttft_s = time.perf_counter() - t0
                content_parts.append(delta["content"])
            rc = delta.get("reasoning_content") or delta.get("reasoning")
            if rc:
                if ttft_s is None:
                    ttft_s = time.perf_counter() - t0
                reason_parts.append(rc)
            for tc in delta.get("tool_calls") or []:
                if ttft_s is None:
                    ttft_s = time.perf_counter() - t0
                idx = int(tc.get("index", 0))
                slot = tool_map.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
        else:
            txt = c0.get("text") or ""
            if txt:
                if ttft_s is None:
                    ttft_s = time.perf_counter() - t0
                content_parts.append(txt)

    wall_s = time.perf_counter() - t0
    pt_det = usage.get("prompt_tokens_details") or {}
    ct_det = usage.get("completion_tokens_details") or {}
    tool_calls = [tool_map[k] for k in sorted(tool_map)]
    return ChatReply(
        content="".join(content_parts),
        reasoning_content="".join(reason_parts),
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        cached_tokens=int(pt_det.get("cached_tokens", usage.get("cached_tokens", 0)) or 0),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        reasoning_tokens=int(ct_det.get("reasoning_tokens", 0) or 0),
        total_tokens=int(usage.get("total_tokens", 0)),
        token_sha=str(tf.get("token_sha", "")),
        token_sha256=str(tf.get("token_sha256", "")),
        token_ids=tf.get("token_ids"),
        drafts=tf.get("drafts"),
        speculative_drafted=spec.get("drafted"),
        speculative_accepted=spec.get("accepted"),
        prefill_seconds=tf.get("prefill_seconds", tf.get("prefill_s")),
        tokens_per_second=tf.get("tokens_per_second"),
        ttft_s=ttft_s if ttft_s is not None else wall_s,
        wall_s=wall_s,
        sse_events=events,
        used_stream_fallback=fallback,
        raw=last_raw,
    )
