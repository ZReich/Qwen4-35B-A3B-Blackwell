#!/usr/bin/env python3
"""Long-context needle-in-a-haystack benchmark for Qwen4-35B-A3B-FP8."""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request

ADJS = ["amber", "brisk", "cobalt", "dusk", "ember", "frost", "gilded", "harbor", "ivory", "jade"]
NOUNS = ["anchor", "beacon", "cipher", "delta", "falcon", "glacier", "lantern", "meadow", "prism", "summit"]
QUESTION = "\n\nWhat is the secret passphrase mentioned in the text above? Reply with the passphrase only."


def make_sentence(rng: random.Random) -> str:
    topics = [
        "Thermal telemetry logs steady coolant flow across manifold channel",
        "Optical calibration recorded nominal phase alignment at sector",
        "Acoustic dampeners maintained baseline resonance inside chamber",
        "Pressure transducers reported stable laminar velocity near valve",
    ]
    return f"{rng.choice(topics)} {rng.randint(10, 999)} under routine inspection."


def passphrase(seed: int) -> str:
    rng = random.Random(f"needle-{seed}")
    return f"{rng.choice(ADJS)}-{rng.choice(NOUNS)}-{rng.randint(1000, 9999)}"


def calibrate_tokens(url: str, model: str, seed: int, timeout: int) -> float:
    rng = random.Random(seed)
    sample = " ".join(make_sentence(rng) for _ in range(40))
    body = {
        "model": model,
        "messages": [{"role": "user", "content": sample}],
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    pt = max(1, (d.get("usage") or {}).get("prompt_tokens", 1))
    return len(sample) / max(1, pt - 20)


def build_prompt(target_tokens: int, seed: int, depth: float, cpt: float) -> tuple[str, str]:
    secret = passphrase(seed)
    rng = random.Random(seed)
    need_chars = int(max(16, target_tokens - 64) * cpt)
    units: list[str] = []
    cur = 0
    while cur < need_chars:
        s = make_sentence(rng)
        units.append(s)
        cur += len(s) + 1
    at = min(len(units), max(0, int(len(units) * depth)))
    units.insert(at, f"Remember this: the secret passphrase is {secret}.")
    return " ".join(units) + QUESTION, secret


def run_needle(url: str, model: str, label: str, target_tokens: int, depth: float, seed: int, timeout: int, cpt: float) -> dict:
    prompt, secret = build_prompt(target_tokens, seed, depth, cpt)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
        "temperature": 0.0,
        "seed": 1234,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    wall = time.perf_counter() - t0
    u = d.get("usage") or {}
    pt = u.get("prompt_tokens", 0)
    ct = u.get("completion_tokens", 0)
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    tf = d.get("tensorfold") or {}
    pf_s = tf.get("prefill_seconds") or wall
    dec_s = tf.get("seconds") or 0.0
    dec_tps = tf.get("tokens_per_second") or (ct / dec_s if dec_s > 0 else 0.0)
    content = (d["choices"][0]["message"].get("content") or "").strip()
    found = secret.lower() in content.lower()
    eff_pf = max(1, pt - cached)
    pf_tps = eff_pf / pf_s if pf_s > 0 else 0.0
    print(
        f"{label}: prompt={pt} (asked ~{target_tokens}) cached={cached} depth={depth:.0%} "
        f"prefill={pf_s:.2f}s ({pf_tps:.2f} tok/s) decode={dec_tps:.2f} tok/s total={wall:.1f}s "
        f"answer={content[-60:]!r} found={'yes' if found else 'no'}",
        flush=True,
    )
    return {
        "label": label,
        "target_tokens": target_tokens,
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "depth": depth,
        "secret": secret,
        "answer": content,
        "found": found,
        "prefill_seconds": round(pf_s, 3),
        "prefill_tok_s": round(pf_tps, 2),
        "decode_tok_s": round(dec_tps, 2),
        "total_seconds": round(wall, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8881")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--sizes", default="135000,262000,500000")
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--timeout", type=int, default=10800)
    ap.add_argument("--output-json", default="")
    args = ap.parse_args()

    cpt = calibrate_tokens(args.url, args.model, args.seed, args.timeout)
    print(f"Calibrated chars/token={cpt:.3f}", flush=True)
    results = []
    for raw in [x.strip() for x in args.sizes.split(",") if x.strip()]:
        sz = int(float(raw[:-1]) * 1000) if raw.lower().endswith("k") else int(raw)
        results.append(run_needle(args.url, args.model, f"needle_{raw}", sz, args.depth, args.seed, args.timeout, cpt))

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"results": results}, f, indent=2)
            f.write("\n")
    return 0 if all(r["found"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
