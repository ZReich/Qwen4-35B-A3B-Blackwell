#!/usr/bin/env python3
"""Pillar 5: MATH_SUITE (10q), CODE_SUITE (5q), Hard-20 (12 math + 8 code), and EXP-224 C=3 race."""
from __future__ import annotations

import concurrent.futures
import math
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from typing import Any

from e2e_client import TensorFoldClient

MATH_SUITE: list[tuple[str, str]] = [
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

CODE_SUITE: list[tuple[str, str]] = [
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

HARD20_MATH: list[tuple[str, str, str]] = [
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

HARD20_CODE: list[tuple[str, str, str]] = [
    ("C1_interval_union_k", "Write a Python function `covered_at_least_k(intervals, k)` returning total integer length covered by >= k half-open `[start, end)` intervals (ignore start>=end; 0 if k<=0). Output only ```python```.", "assert covered_at_least_k([(0, 10), (2, 8), (4, 12)], 2) == 8\nassert covered_at_least_k([(0, 10), (2, 8), (4, 12)], 3) == 4\nassert covered_at_least_k([(-10**12, 10**12), (-5, 5), (0, 10)], 2) == 15\nassert covered_at_least_k([(0, 5)], 0) == 0\n"),
    ("C2_expr_eval_pow_unary", "Write a Python function `eval_expr(s)` supporting ints, `()`, `+`, `-`, `*`, `//`, right-assoc `**`, unary `-`/`+` (with `-2**2 == -4`). No `eval`/`ast`. Output only ```python```.", "assert eval_expr('-2**2') == -4\nassert eval_expr('(-2)**2') == 4\nassert eval_expr('2**3**2') == 512\nassert eval_expr('--3 + 4 * (2 - 5)') == -9\n"),
    ("C3_topo_lex_smallest", "Write `lex_topo(n, edges)` returning lexicographically smallest topo sort of `0..n-1` (`[]` on cycle, deduplicating edges). Output only ```python```.", "assert lex_topo(4, [(2, 0), (2, 1), (3, 1)]) == [2, 0, 3, 1]\nassert lex_topo(3, [(0, 1), (0, 1), (1, 2)]) == [0, 1, 2]\nassert lex_topo(3, [(0, 1), (1, 2), (2, 0)]) == []\n"),
    ("C4_regex_star_dot_plus", "Write `full_match(text, pattern)` supporting `.`, `*`, `+`, `?` without `re` in O(len(text)*len(pattern)). Output only ```python```.", "assert full_match('aaab', 'a+b') is True\nassert full_match('b', 'a+b') is False\nassert full_match('a'*30, 'a*a*a*a*a*b') is False\nassert full_match('mississippi', 'mis*is*ip*.') is True\n"),
    ("C5_min_window_subseq", "Write `min_window_subseq(s, t)` returning shortest substring of `s` containing `t` as subsequence (`''` if impossible). Output only ```python```.", "assert min_window_subseq('abcdebdde', 'bde') == 'bcde'\nassert min_window_subseq('ba', 'ab') == ''\nassert min_window_subseq('abacb', 'ab') == 'ab'\n"),
    ("C6_lru_ttl_cache", "Write class `LRUTTLCache(capacity)` with `put(key, value, now, ttl)` and `get(key, now)` purging expired (`now >= exp`) entries before LRU eviction. Output only ```python```.", "c = LRUTTLCache(2)\nc.put('a', 1, now=0, ttl=5)\nc.put('b', 2, now=1, ttl=10)\nassert c.get('a', now=4) == 1\nassert c.get('a', now=5) == -1\nc.put('c', 3, now=5, ttl=10)\nassert c.get('b', now=5) == 2\n"),
    ("C7_eval_rpn", CODE_SUITE[2][0], CODE_SUITE[2][1]),
    ("C8_shortest_path", CODE_SUITE[3][0], CODE_SUITE[3][1]),
]


def verify_math_suite_ground_truth() -> None:
    """Programmatically assert all 10 MATH_SUITE ground-truth answers."""
    assert (17 ** 3 - 13 ** 3) % 4 == 0
    assert str((17 ** 3 - 13 ** 3) // 4) == MATH_SUITE[0][1]
    assert str(sum(1 for n in range(1, 501) if (n % 3 == 0 or n % 5 == 0) and n % 15 != 0)) == MATH_SUITE[1][1]
    avg_spd = Fraction(240, 1) / (Fraction(120, 60) + Fraction(120, 40))
    assert avg_spd.denominator == 1 and str(avg_spd.numerator) == MATH_SUITE[2][1]
    primes_50_80 = [n for n in range(51, 80) if all(n % d != 0 for d in range(2, int(n ** 0.5) + 1))]
    assert str(sum(primes_50_80)) == MATH_SUITE[3][1]
    dioph = [x * y for x in range(1, 53) for y in range(1, 53) if 5 * x + 7 * y == 53]
    assert len(dioph) == 1 and str(dioph[0]) == MATH_SUITE[4][1]
    assert str(pow(2, 100, 7)) == MATH_SUITE[5][1]
    assert str(sum(1 for a in range(1, 7) for b in range(1, 7) if a + b > 9)) == MATH_SUITE[6][1]
    det = 2 * (1 * 2 - 4 * 2) - 5 * (3 * 2 - 4 * 1) + 1 * (3 * 2 - 1 * 1)
    assert str(det) == MATH_SUITE[7][1]
    assert str(2 * math.factorial(5)) == MATH_SUITE[8][1]
    k_cube = next(k for k in range(1, 1000) if round((72 * k) ** (1.0 / 3.0)) ** 3 == 72 * k)
    assert str(k_cube) == MATH_SUITE[9][1]


def verify_hard20_ground_truth() -> None:
    """Analytically assert all 12 Hard-20 math answers in pure Python."""
    assert str(pow(7, pow(7, 7, 40), 100)) == HARD20_MATH[0][2]
    assert str(sum(1 for p in permutations(range(1, 7)) if all(p[i] != i + 1 for i in range(6)) and p[0] != 2)) == HARD20_MATH[1][2]
    assert str(sum(1 for a in range(1, 30) for b in range(a + 1, 30) for c in [30 - a - b] if b < c and a + b > c)) == HARD20_MATH[2][2]
    def v5(k: int) -> int:
        s = 0
        while k:
            k //= 5
            s += k
        return s
    assert str(sum(v5(k) for k in range(1, 26))) == HARD20_MATH[3][2]
    assert str(math.comb(100, 50) % 101) == HARD20_MATH[4][2]
    a, b = 1, 1
    for _ in range(28):
        a, b = b, a + b
    assert str(b % 100) == HARD20_MATH[5][2]
    dp = [[0] * 7 for _ in range(7)]
    dp[0][0] = 1
    for i in range(7):
        for j in range(7):
            if (i, j) in ((3, 3), (4, 2)):
                dp[i][j] = 0
            elif (i, j) != (0, 0):
                dp[i][j] = (dp[i - 1][j] if i > 0 else 0) + (dp[i][j - 1] if j > 0 else 0)
    assert str(dp[6][6]) == HARD20_MATH[6][2]
    memo_p08: dict[int, int] = {}

    def f_p08(n: int) -> int:
        if n <= 1:
            return 1
        if n in memo_p08:
            return memo_p08[n]
        memo_p08[n] = f_p08(n - 1) + 2 * f_p08(n - 2) - (1 if n % 3 == 0 else 0)
        return memo_p08[n]

    assert str(f_p08(12)) == HARD20_MATH[7][2]
    assert str(sum(1 for mask in range(1 << 12) if sum(i + 1 for i in range(12) if (mask >> i) & 1) % 3 == 0)) == HARD20_MATH[8][2]
    x = 1
    for _ in range(1000):
        x = ((x * 3) ^ (x >> 1)) & 63
    assert str(x) == HARD20_MATH[9][2]
    mat = [
        [Fraction(1, 2), Fraction(-1, 2), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(1, 2), Fraction(-1, 2), Fraction(1)],
        [Fraction(-1, 2), Fraction(0), Fraction(1), Fraction(1)],
    ]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(mat[r][col]))
        mat[col], mat[piv] = mat[piv], mat[col]
        for r in range(3):
            if r != col and mat[r][col]:
                fac = mat[r][col] / mat[col][col]
                mat[r] = [mat[r][c] - fac * mat[col][c] for c in range(4)]
    e_hth = mat[0][3] / mat[0][0]
    assert e_hth.denominator == 1 and str(e_hth.numerator) == HARD20_MATH[10][2]
    assert str(sum(k * k for k in range(1, 8, 2))) == HARD20_MATH[11][2]


def extract_final_int(text: str) -> str:
    m = re.findall(r"FINAL:\s*(-?\d+(?:,\d{3})*)", text or "")
    if m:
        return m[-1].replace(",", "")
    b = re.findall(r"\\boxed\{([^{}]+)\}", text or "")
    if b:
        nums = re.findall(r"-?\d+", b[-1].replace(",", ""))
        if nums:
            return nums[-1]
    nums = re.findall(r"-?\d+", text or "")
    return nums[-1] if nums else ""


def extract_python_block(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", flags=re.S | re.I)
    return blocks[-1].strip() if blocks else (text or "").strip()


def run_python_code_tests(code: str, tests: str) -> tuple[bool, str]:
    token = f"__E2E_OK_{secrets.token_hex(8)}__"
    script = code + "\n\n" + tests + f"\nprint({token!r})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8", newline="\n") as f:
        f.write(script)
        path = Path(f.name)
    try:
        proc = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=8)
        if proc.returncode == 0 and token in proc.stdout.splitlines():
            return True, "PASS"
        detail = (proc.stderr or proc.stdout).strip()[:200]
        return False, detail or f"missing completion sentinel (rc={proc.returncode})"
    except Exception as exc:
        return False, str(exc)
    finally:
        path.unlink(missing_ok=True)


def run_math_suite(client: TensorFoldClient, model: str, *, reasoning_effort: str = "none") -> dict[str, Any]:
    verify_math_suite_ground_truth()
    ok_cnt = 0
    rows: list[dict[str, Any]] = []
    for idx, (q, ans) in enumerate(MATH_SUITE):
        r = client.chat(
            [{"role": "user", "content": q}],
            model=model,
            max_tokens=2048,
            temperature=0.0,
            seed=42 + idx,
            reasoning_effort=reasoning_effort,
        )
        got = extract_final_int(r.content)
        ok = got == ans
        ok_cnt += int(ok)
        rows.append({"idx": idx, "want": ans, "got": got, "ok": ok})
    return {"passed": ok_cnt, "total": len(MATH_SUITE), "acc_pct": round(100.0 * ok_cnt / len(MATH_SUITE), 1), "rows": rows}


def run_code_suite(client: TensorFoldClient, model: str, *, reasoning_effort: str = "none") -> dict[str, Any]:
    ok_cnt = 0
    rows: list[dict[str, Any]] = []
    for idx, (q, tests) in enumerate(CODE_SUITE):
        r = client.chat(
            [{"role": "user", "content": q}],
            model=model,
            max_tokens=1024,
            temperature=0.0,
            seed=142 + idx,
            reasoning_effort=reasoning_effort,
        )
        ok, detail = run_python_code_tests(extract_python_block(r.content), tests)
        ok_cnt += int(ok)
        rows.append({"idx": idx, "ok": ok, "detail": detail})
    return {"passed": ok_cnt, "total": len(CODE_SUITE), "pass_pct": round(100.0 * ok_cnt / len(CODE_SUITE), 1), "rows": rows}


def run_hard20_suite(client: TensorFoldClient, model: str, *, reasoning_effort: str = "none") -> dict[str, Any]:
    verify_hard20_ground_truth()
    m_ok = 0
    for idx, (pid, q, gt) in enumerate(HARD20_MATH):
        r = client.chat([{"role": "user", "content": q}], model=model, max_tokens=2048, temperature=0.0, seed=42 + idx, reasoning_effort=reasoning_effort)
        if extract_final_int(r.content) == gt:
            m_ok += 1
    c_ok = 0
    for idx, (cid, q, tests) in enumerate(HARD20_CODE):
        r = client.chat([{"role": "user", "content": q}], model=model, max_tokens=1024, temperature=0.0, seed=242 + idx, reasoning_effort=reasoning_effort)
        ok, _ = run_python_code_tests(extract_python_block(r.content), tests)
        c_ok += int(ok)
    total = len(HARD20_MATH) + len(HARD20_CODE)
    return {
        "math_passed": m_ok,
        "math_total": len(HARD20_MATH),
        "code_passed": c_ok,
        "code_total": len(HARD20_CODE),
        "total_passed": m_ok + c_ok,
        "total": total,
        "acc_pct": round(100.0 * (m_ok + c_ok) / total, 1),
    }


def run_exp224_c3_race(
    client: TensorFoldClient,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 1024,
    reasoning_effort: str = "medium",
    early_cancel: bool = True,
) -> dict[str, Any]:
    """EXP-224 C=3 parallel SSE race with 2-of-3 agreement early cancel and configurable effort."""
    stop_ev = threading.Event()
    t0 = time.perf_counter()
    early_cancelled = False
    done_order: list[dict[str, Any]] = []

    def _one(slot: int) -> dict[str, Any]:
        try:
            rep = client.chat(
                messages,
                model=model,
                max_tokens=max_tokens,
                temperature=0.6,
                seed=101 * (slot + 1),
                stream=True,
                reasoning_effort=reasoning_effort,
                stop_event=stop_ev,
            )
            aborted = stop_ev.is_set() and rep.finish_reason is None
            return {"ans": extract_final_int(rep.content), "tokens": rep.completion_tokens or 1, "aborted": aborted}
        except Exception as exc:
            return {"ans": "", "tokens": 0, "aborted": stop_ev.is_set(), "error": str(exc)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_one, i) for i in range(3)]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            done_order.append(res)
            if early_cancel and len(done_order) == 2:
                a0, a1 = done_order[0].get("ans", ""), done_order[1].get("ans", "")
                if a0 and a0 == a1:
                    stop_ev.set()
                    early_cancelled = True

    wall_s = round(time.perf_counter() - t0, 4)
    valid = [r for r in done_order if not r.get("aborted") and r.get("ans")]
    if not valid:
        final_ans = ""
    else:
        top_ans, top_cnt = Counter(r["ans"] for r in valid).most_common(1)[0]
        if top_cnt >= 2:
            final_ans = top_ans
        else:
            valid.sort(key=lambda r: r["tokens"])
            final_ans = valid[0]["ans"]
    return {
        "ans": final_ans,
        "early_cancelled": early_cancelled,
        "reasoning_effort": reasoning_effort,
        "wall_s": wall_s,
        "branches": done_order,
    }
