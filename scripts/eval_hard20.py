#!/usr/bin/env python3
"""Standalone Quality Evaluator: Math (10), Code (5), and Hard-20 (12 Math + 8 Code)."""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from fractions import Fraction
from itertools import permutations
from pathlib import Path

MATH_SUITE = [
    ("Compute the exact integer value of (17^3 - 13^3) / 4. End your reply with FINAL: <number>.", "679"),
    ("How many positive integers n <= 500 are divisible by 3 or 5, but NOT by 15? End with FINAL: <number>.", "200"),
    ("A train travels 120 km at 60 km/h and returns 120 km at 40 km/h. What is the average speed in km/h for the round trip? End with FINAL: <number>.", "48"),
    ("Find the sum of all prime numbers between 50 and 80. End with FINAL: <number>.", "463"),
    ("If 5x + 7y = 53 and x, y are positive integers, what is x * y? End with FINAL: <number>.", "20"),
    ("What is the remainder when 2^100 is divided by 7? End with FINAL: <number>.", "2"),
    ("A fair 6-sided die is rolled twice. How many of the 36 ordered outcomes have a sum strictly greater than 9? End with FINAL: <number>.", "6"),
    ("Compute the determinant of [[2, 5, 1], [3, 1, 4], [1, 2, 2]]. End with FINAL: <number>.", "-17"),
    ("In how many ways can 6 people sit in a row if Alice and Bob must sit next to each other? End with FINAL: <number>.", "240"),
    ("Find the smallest positive integer k such that 72 * k is a perfect cube. End with FINAL: <number>.", "3"),
]

CODE_SUITE = [
    (
        "Write ONLY a Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals and returns them sorted. Put code in a ```python``` block.",
        "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
        "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
        "assert merge_intervals([]) == []\n"
        "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n",
    ),
    (
        "Write ONLY a Python function `lru_simulate(cap, ops)` where ops is a list of ('put', k, v) or ('get', k) tuples, returning a list of get results (-1 if missing). Put code in a ```python``` block.",
        "assert lru_simulate(2, [('put',1,10),('put',2,20),('get',1),('put',3,30),('get',2),('get',3)]) == [10, -1, 30]\n"
        "assert lru_simulate(1, [('put',1,1),('put',2,2),('get',1),('get',2)]) == [-1, 2]\n",
    ),
    (
        "Write ONLY a Python function `eval_rpn(tokens)` that evaluates Reverse Polish Notation integers with +,-,*,/ (truncating division toward zero). Put code in a ```python``` block.",
        "assert eval_rpn(['2','1','+','3','*']) == 9\n"
        "assert eval_rpn(['4','13','5','/','+']) == 6\n"
        "assert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\n",
    ),
    (
        "Write ONLY a Python function `shortest_path(n, edges, src, dst)` using Dijkstra for non-negative weighted directed edges (u, v, w) on nodes 0..n-1; return -1 if unreachable. Put code in a ```python``` block.",
        "assert shortest_path(4, [(0,1,1),(1,2,2),(0,2,5),(2,3,1)], 0, 3) == 4\n"
        "assert shortest_path(3, [(0,1,2)], 0, 2) == -1\n"
        "assert shortest_path(2, [], 0, 0) == 0\n",
    ),
    (
        "Write ONLY a Python function `is_valid_json_brackets(s)` that checks balanced (), [], {} ignoring characters inside double-quoted strings (respecting \\\" escapes). Put code in a ```python``` block.",
        "assert is_valid_json_brackets('{\"a\": [1, \"}\", (2)]}') is True\n"
        "assert is_valid_json_brackets('{\"a\": [1, 2}') is False\n"
        "assert is_valid_json_brackets('\"[unclosed\" + {}') is True\n"
        "assert is_valid_json_brackets('\"\\\\\"\" + []') is True\n",
    ),
]

HARD20_MATH = [
    ("P01_mod_tower", "Find the last two digits (as an integer from 0 to 99, no leading zero needed) of 7^(7^7). Put ONLY the final integer inside \\boxed{}.", "43"),
    ("P02_derangement_constrained", "How many permutations (a1, a2, a3, a4, a5, a6) of {1,2,3,4,5,6} satisfy a_i != i for all i, AND a_1 != 2? Put ONLY the final integer inside \\boxed{}.", "212"),
    ("P03_diophantine_grid", "Find the number of ordered triples of positive integers (a, b, c) such that a + b + c = 30 and a < b < c and a + b > c. Put ONLY the final integer inside \\boxed{}.", "12"),
    ("P04_trailing_zeros_product", "Let N = 1! * 2! * 3! * ... * 25!. Find the highest power of 5 dividing N (i.e., v_5(N)). Put ONLY the final integer inside \\boxed{}.", "56"),
    ("P05_binom_mod", "Compute C(100, 50) mod 101. Put ONLY the final integer inside \\boxed{}.", "1"),
    ("P06_fibonacci_gcd", "Let F_1 = 1, F_2 = 1, F_n = F_{n-1} + F_{n-2}. What is the remainder when F_30 is divided by 100? Put ONLY the final integer inside \\boxed{}.", "40"),
    ("P07_grid_avoid_center", "How many shortest lattice paths from (0,0) to (6,6) using only steps (+1,0) and (0,+1) NEVER pass through (3,3) AND NEVER pass through (4,2)? Put ONLY the final integer inside \\boxed{}.", "299"),
    ("P08_rec_func_python", "What exact integer does this Python snippet print?\n```python\ndef f(n, memo={}):\n    if n <= 1: return 1\n    if n in memo: return memo[n]\n    memo[n] = f(n-1) + 2*f(n-2) - (1 if n % 3 == 0 else 0)\n    return memo[n]\nprint(f(12))\n```\nPut ONLY the final integer inside \\boxed{}.", "2341"),
    ("P09_subset_sum_mod", "How many subsets of {1, 2, 3, ..., 12} (including the empty set) have a sum of elements that is divisible by 3? Put ONLY the final integer inside \\boxed{}.", "1376"),
    ("P10_xor_cycle", "Start with x = 1. Repeat 1000 times: x = ((x * 3) ^ (x >> 1)) & 63. What is the final value of x? Put ONLY the final integer inside \\boxed{}.", "26"),
    ("P11_expected_coin", "A fair coin is tossed repeatedly until the pattern HTH appears. Let E be the expected number of tosses. Put ONLY the exact integer value of E inside \\boxed{}.", "10"),
    ("P12_divisor_sum_sq", "Find the sum of all positive integers n <= 50 such that n has an odd number of positive divisors AND n is NOT divisible by 4. Put ONLY the final integer inside \\boxed{}.", "84"),
]

HARD20_CODE = [
    ("C1_interval_union_k", "Write a Python function `covered_at_least_k(intervals, k)` returning total integer length covered by >= k half-open `[start, end)` intervals (ignore start>=end; 0 if k<=0). Output only ```python```.", "assert covered_at_least_k([(0, 10), (2, 8), (4, 12)], 2) == 8\nassert covered_at_least_k([(0, 10), (2, 8), (4, 12)], 3) == 4\nassert covered_at_least_k([(-10**12, 10**12), (-5, 5), (0, 10)], 2) == 15\nassert covered_at_least_k([(0, 5)], 0) == 0\n"),
    ("C2_expr_eval_pow_unary", "Write a Python function `eval_expr(s)` supporting ints, `()`, `+`, `-`, `*`, `//`, right-assoc `**`, unary `-`/`+` (with `-2**2 == -4`). No `eval`/`ast`. Output only ```python```.", "assert eval_expr('-2**2') == -4\nassert eval_expr('(-2)**2') == 4\nassert eval_expr('2**3**2') == 512\nassert eval_expr('--3 + 4 * (2 - 5)') == -9\n"),
    ("C3_topo_lex_smallest", "Write `lex_topo(n, edges)` returning lexicographically smallest topo sort of `0..n-1` (`[]` on cycle, deduplicating edges). Output only ```python```.", "assert lex_topo(4, [(2, 0), (2, 1), (3, 1)]) == [2, 0, 3, 1]\nassert lex_topo(3, [(0, 1), (0, 1), (1, 2)]) == [0, 1, 2]\nassert lex_topo(3, [(0, 1), (1, 2), (2, 0)]) == []\n"),
    ("C4_regex_star_dot_plus", "Write `full_match(text, pattern)` supporting `.`, `*`, `+`, `?` without `re` in O(len(text)*len(pattern)). Output only ```python```.", "assert full_match('aaab', 'a+b') is True\nassert full_match('b', 'a+b') is False\nassert full_match('a'*30, 'a*a*a*a*a*b') is False\nassert full_match('mississippi', 'mis*is*ip*.') is True\n"),
    ("C5_min_window_subseq", "Write `min_window_subseq(s, t)` returning shortest substring of `s` containing `t` as subsequence (`''` if impossible). Output only ```python```.", "assert min_window_subseq('abcdebdde', 'bde') == 'bcde'\nassert min_window_subseq('ba', 'ab') == ''\nassert min_window_subseq('abacb', 'ab') == 'ab'\n"),
    ("C6_lru_ttl_cache", "Write class `LRUTTLCache(capacity)` with `put(key, value, now, ttl)` and `get(key, now)` purging expired (`now >= exp`) entries before LRU eviction. Output only ```python```.", "c = LRUTTLCache(2)\nc.put('a', 1, now=0, ttl=5)\nc.put('b', 2, now=1, ttl=10)\nassert c.get('a', now=4) == 1\nassert c.get('a', now=5) == -1\nc.put('c', 3, now=5, ttl=10)\nassert c.get('b', now=5) == 2\n"),
    ("C7_eval_rpn", CODE_SUITE[2][0], CODE_SUITE[2][1]),
    ("C8_shortest_path", CODE_SUITE[3][0], CODE_SUITE[3][1]),
]


def verify_ground_truth() -> None:
    assert (17**3 - 13**3) % 4 == 0
    assert str((17**3 - 13**3) // 4) == MATH_SUITE[0][1]
    assert str(sum(1 for n in range(1, 501) if (n % 3 == 0 or n % 5 == 0) and n % 15 != 0)) == MATH_SUITE[1][1]
    avg = Fraction(240, 1) / (Fraction(120, 60) + Fraction(120, 40))
    assert avg.denominator == 1 and str(avg.numerator) == MATH_SUITE[2][1]
    primes = [n for n in range(51, 80) if all(n % d != 0 for d in range(2, int(n**0.5) + 1))]
    assert str(sum(primes)) == MATH_SUITE[3][1]
    dioph = [x * y for x in range(1, 53) for y in range(1, 53) if 5 * x + 7 * y == 53]
    assert len(dioph) == 1 and str(dioph[0]) == MATH_SUITE[4][1]
    assert str(pow(2, 100, 7)) == MATH_SUITE[5][1]
    assert str(sum(1 for a in range(1, 7) for b in range(1, 7) if a + b > 9)) == MATH_SUITE[6][1]
    det = 2 * (1 * 2 - 4 * 2) - 5 * (3 * 2 - 4 * 1) + 1 * (3 * 2 - 1 * 1)
    assert str(det) == MATH_SUITE[7][1]
    assert str(2 * math.factorial(5)) == MATH_SUITE[8][1]
    k_cube = next(k for k in range(1, 1000) if round((72 * k) ** (1.0 / 3.0)) ** 3 == 72 * k)
    assert str(k_cube) == MATH_SUITE[9][1]

    p01 = pow(7, pow(7, 7, 40), 100)
    p02 = sum(1 for p in permutations(range(1, 7)) if all(p[i] != i + 1 for i in range(6)) and p[0] != 2)
    p03 = sum(1 for a in range(1, 30) for b in range(a + 1, 30) for c in [30 - a - b] if b < c and a + b > c)
    def v5(k):
        s = 0
        while k:
            k //= 5
            s += k
        return s
    p04 = sum(v5(k) for k in range(1, 26))
    p05 = math.comb(100, 50) % 101
    a, b = 1, 1
    for _ in range(28):
        a, b = b, a + b
    p06 = b % 100
    dp = [[0] * 7 for _ in range(7)]
    dp[0][0] = 1
    for i in range(7):
        for j in range(7):
            if (i, j) in ((0, 0), (3, 3), (4, 2)):
                if (i, j) != (0, 0):
                    dp[i][j] = 0
                continue
            dp[i][j] = (dp[i - 1][j] if i > 0 else 0) + (dp[i][j - 1] if j > 0 else 0)
    p07 = dp[6][6]
    memo = {}
    def f(n):
        if n <= 1:
            return 1
        if n in memo:
            return memo[n]
        memo[n] = f(n - 1) + 2 * f(n - 2) - (1 if n % 3 == 0 else 0)
        return memo[n]
    p08 = f(12)
    cnt = [1, 0, 0]
    for x in range(1, 13):
        ncnt = cnt[:]
        for r in range(3):
            ncnt[(r + x) % 3] += cnt[r]
        cnt = ncnt
    p09 = cnt[0]
    x = 1
    for _ in range(1000):
        x = ((x * 3) ^ (x >> 1)) & 63
    p10 = x
    p11 = 10
    p12 = sum(k * k for k in range(1, 8, 2))
    expected = [p01, p02, p03, p04, p05, p06, p07, p08, p09, p10, p11, p12]
    for idx, val in enumerate(expected):
        assert str(val) == HARD20_MATH[idx][2], f"Mismatch on {HARD20_MATH[idx][0]}: {val} != {HARD20_MATH[idx][2]}"


def post_chat(url: str, model: str, prompt: str, max_tokens: int, seed: int, thinking: bool = False):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read())
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "")
    reasoning = (msg.get("reasoning_content") or "")
    usage = data.get("usage") or {}
    return content, reasoning, usage.get("completion_tokens", 0), dt


def extract_final(text: str) -> str:
    m = re.findall(r"FINAL:\s*(-?\d+)", text)
    if m:
        return m[-1]
    b = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if b:
        nums = re.findall(r"-?\d+", b[-1].replace(",", ""))
        return nums[-1] if nums else b[-1].strip()
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else ""


def extract_python(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return m[-1] if m else text


def run_code_test(code: str, tests: str) -> bool:
    script = code + "\n\n" + tests + "\nprint('PASS')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=8)
        return p.returncode == 0 and "PASS" in p.stdout
    except Exception:
        return False
    finally:
        Path(path).unlink(missing_ok=True)


def main() -> int:
    verify_ground_truth()
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8881")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--output-json", default="")
    args = ap.parse_args()

    post_chat(args.url, args.model, "Say OK.", 8, 1, args.thinking)

    math_ok, math_toks, math_details = 0, 0, []
    for i, (q, ans) in enumerate(MATH_SUITE):
        txt, reas, ct, dt = post_chat(args.url, args.model, q, args.max_tokens, 42 + i, args.thinking)
        math_toks += ct
        got = extract_final(txt or reas[-400:])
        ok = (got == ans)
        math_ok += int(ok)
        math_details.append({"idx": i + 1, "got": got, "want": ans, "ok": ok, "tokens": ct, "dt": round(dt, 2)})
        print(f"  [Math {i+1:02d}/10] {'PASS' if ok else 'FAIL'} (got={got or '?'}, want={ans}, toks={ct})", flush=True)

    code_ok, code_toks, code_details = 0, 0, []
    for i, (q, tests) in enumerate(CODE_SUITE):
        txt, _, ct, dt = post_chat(args.url, args.model, q, args.max_tokens, 142 + i, args.thinking)
        code_toks += ct
        ok = run_code_test(extract_python(txt), tests)
        code_ok += int(ok)
        code_details.append({"idx": i + 1, "ok": ok, "tokens": ct, "dt": round(dt, 2)})
        print(f"  [Code {i+1:02d}/05] {'PASS' if ok else 'FAIL'} (toks={ct})", flush=True)

    h20_math_ok, h20_code_ok, h20_toks, h20_details = 0, 0, 0, []
    for i, (pid, q, ans) in enumerate(HARD20_MATH):
        txt, reas, ct, dt = post_chat(args.url, args.model, q, args.max_tokens, 242 + i, args.thinking)
        h20_toks += ct
        got = extract_final(txt or reas[-400:])
        ok = (got == ans)
        h20_math_ok += int(ok)
        h20_details.append({"id": pid, "kind": "math", "got": got, "want": ans, "ok": ok, "tokens": ct, "dt": round(dt, 2)})
        print(f"  [Hard20-M {pid:28s}] {'PASS' if ok else 'FAIL'} (got={got or '?'}, want={ans}, toks={ct})", flush=True)

    for i, (pid, q, tests) in enumerate(HARD20_CODE):
        txt, _, ct, dt = post_chat(args.url, args.model, q, args.max_tokens, 342 + i, args.thinking)
        h20_toks += ct
        ok = run_code_test(extract_python(txt), tests)
        h20_code_ok += int(ok)
        h20_details.append({"id": pid, "kind": "code", "ok": ok, "tokens": ct, "dt": round(dt, 2)})
        print(f"  [Hard20-C {pid:28s}] {'PASS' if ok else 'FAIL'} (toks={ct})", flush=True)

    solved_mc = max(1, math_ok + code_ok)
    summary = {
        "model": args.model,
        "thinking": args.thinking,
        "math_ok": math_ok,
        "math_total": len(MATH_SUITE),
        "math_acc": round(100.0 * math_ok / len(MATH_SUITE), 1),
        "code_ok": code_ok,
        "code_total": len(CODE_SUITE),
        "code_pass1": round(100.0 * code_ok / len(CODE_SUITE), 1),
        "tokens_per_solve": round((math_toks + code_toks) / solved_mc, 1),
        "hard20_ok": h20_math_ok + h20_code_ok,
        "hard20_total": len(HARD20_MATH) + len(HARD20_CODE),
        "hard20_acc": round(100.0 * (h20_math_ok + h20_code_ok) / (len(HARD20_MATH) + len(HARD20_CODE)), 1),
        "hard20_math_ok": h20_math_ok,
        "hard20_code_ok": h20_code_ok,
        "hard20_tokens": h20_toks,
        "math_details": math_details,
        "code_details": code_details,
        "hard20_details": h20_details,
    }
    print(f"SUMMARY: Math={math_ok}/10 ({summary['math_acc']}%) Code={code_ok}/5 ({summary['code_pass1']}%) "
          f"Hard-20={summary['hard20_ok']}/20 ({summary['hard20_acc']}%)", flush=True)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
