#!/usr/bin/env python3
"""Pillar 4: Parameterized Long-Context Needle Recall (4k..1M) + Turn-2 cached decode."""
from __future__ import annotations

import hashlib
from typing import Any

from e2e_client import TensorFoldClient

_FILLER = "The quick archival observer logs deterministic telemetry blocks across sectors. "


def generate_passkey(target_tokens: int, seed: int = 7) -> str:
    digest = hashlib.sha256(f"needle-{target_tokens}-{seed}".encode("utf-8")).hexdigest()[:6].upper()
    return f"LAB-KEY-{digest}-{target_tokens}"


def build_needle_prompt(target_tokens: int, depth: float = 0.5, seed: int = 7) -> tuple[str, str]:
    passkey = generate_passkey(target_tokens, seed=seed)
    needle = f" Remember this: the exact secret passkey is {passkey}. "
    # Approximate 3 chars per token (conservative for BPE/mock) minus overhead
    approx_chars = max(120, target_tokens * 3 - len(needle) - 128)
    hay = (_FILLER * (approx_chars // len(_FILLER) + 1))[:approx_chars]
    split = max(0, min(len(hay), int(len(hay) * depth)))
    prompt = (
        hay[:split]
        + needle
        + hay[split:]
        + "\n\nWhat is the exact secret passkey mentioned in the text above? Reply with the passkey only."
    )
    return prompt, passkey


def gate_sizes_by_context(
    sizes: tuple[int, ...],
    max_model_len: int,
    safety_margin: int = 1024,
) -> list[int]:
    """Filter target needle context sizes to those fitting inside max_model_len."""
    if max_model_len <= 0:
        return list(sizes)
    return [sz for sz in sizes if sz + safety_margin <= max_model_len]


def run_needle_test(
    client: TensorFoldClient,
    model: str,
    target_tokens: int,
    *,
    depth: float = 0.5,
    seed: int = 7,
    turn2_cached: bool = False,
) -> dict[str, Any]:
    prompt, passkey = build_needle_prompt(target_tokens, depth=depth, seed=seed)
    msgs = [{"role": "user", "content": prompt}]
    r1 = client.chat(msgs, model=model, max_tokens=64, temperature=0.0, seed=1234, reasoning_effort="none")
    recalled = passkey in r1.content
    res: dict[str, Any] = {
        "target_tokens": target_tokens,
        "depth": depth,
        "passkey": passkey,
        "prompt_tokens": r1.prompt_tokens,
        "recalled": recalled,
        "response": r1.content.strip(),
        "ttft_ms": round(r1.ttft_s * 1000.0, 2),
        "turn1_cached": r1.cached_tokens,
        "passed": recalled,
    }
    if turn2_cached:
        msgs2 = msgs + [
            {"role": "assistant", "content": r1.content or passkey},
            {"role": "user", "content": "Repeat that exact secret passkey once more."},
        ]
        r2 = client.chat(msgs2, model=model, max_tokens=32, temperature=0.0, seed=1235, reasoning_effort="none")
        res["turn2_recalled"] = passkey in r2.content
        res["turn2_prompt_tokens"] = r2.prompt_tokens
        res["turn2_cached_tokens"] = r2.cached_tokens
        res["turn2_reuse_ratio"] = round(r2.cached_tokens / max(1, r2.prompt_tokens), 4)
        res["passed"] = recalled and res["turn2_recalled"] and r2.cached_tokens > 0
    return res
