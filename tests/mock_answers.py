#!/usr/bin/env python3
"""Deterministic oracle responder for EphemeralMockServer offline testing."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_MATH_ANSWERS = [
    ("17^3 - 13^3", "FINAL: 679"),
    ("divisible by 3 or 5, but NOT by 15", "FINAL: 200"),
    ("120 km at 60 km/h", "FINAL: 48"),
    ("prime numbers between 50 and 80", "FINAL: 463"),
    ("5x + 7y = 53", "FINAL: 20"),
    ("2^100 is divided by 7", "FINAL: 2"),
    ("6-sided die is rolled twice", "FINAL: 6"),
    ("[[2, 5, 1], [3, 1, 4], [1, 2, 2]]", "FINAL: -17"),
    ("6 people sit in a row", "FINAL: 240"),
    ("72 * k is a perfect cube", "FINAL: 3"),
]

_HARD20_MATH = [
    ("7^(7^7)", r"\boxed{43}"),
    ("a_1 != 2", r"\boxed{212}"),
    ("a + b + c = 30", r"\boxed{12}"),
    ("1! * 2! * 3! * ... * 25!", r"\boxed{56}"),
    ("C(100, 50) mod 101", r"\boxed{1}"),
    ("F_30 is divided by 100", r"\boxed{40}"),
    ("NEVER pass through (3,3)", r"\boxed{299}"),
    ("def f(n, memo={}):", r"\boxed{2341}"),
    ("subsets of {1, 2, 3, ..., 12}", r"\boxed{1376}"),
    ("((x * 3) ^ (x >> 1)) & 63", r"\boxed{26}"),
    ("pattern HTH appears", r"\boxed{10}"),
    ("odd number of positive divisors", r"\boxed{84}"),
]

_CODE_SOLUTIONS: list[tuple[str, str]] = [
    (
        "merge_intervals(",
        "```python\n"
        "def merge_intervals(intervals):\n"
        "    if not intervals:\n"
        "        return []\n"
        "    pts = sorted(intervals)\n"
        "    out = [list(pts[0])]\n"
        "    for a, b in pts[1:]:\n"
        "        if a <= out[-1][1]:\n"
        "            out[-1][1] = max(out[-1][1], b)\n"
        "        else:\n"
        "            out.append([a, b])\n"
        "    return out\n"
        "```",
    ),
    (
        "lru_simulate(",
        "```python\n"
        "from collections import OrderedDict\n"
        "def lru_simulate(cap, ops):\n"
        "    d = OrderedDict()\n"
        "    res = []\n"
        "    for op in ops:\n"
        "        if op[0] == 'put':\n"
        "            _, k, v = op\n"
        "            if k in d:\n"
        "                d.move_to_end(k)\n"
        "            d[k] = v\n"
        "            if len(d) > cap:\n"
        "                d.popitem(last=False)\n"
        "        else:\n"
        "            k = op[1]\n"
        "            if k in d:\n"
        "                d.move_to_end(k)\n"
        "                res.append(d[k])\n"
        "            else:\n"
        "                res.append(-1)\n"
        "    return res\n"
        "```",
    ),
    (
        "eval_rpn(",
        "```python\n"
        "def eval_rpn(tokens):\n"
        "    st = []\n"
        "    for t in tokens:\n"
        "        if t in ('+', '-', '*', '/'):\n"
        "            b, a = st.pop(), st.pop()\n"
        "            if t == '+': st.append(a + b)\n"
        "            elif t == '-': st.append(a - b)\n"
        "            elif t == '*': st.append(a * b)\n"
        "            else: st.append(int(a / b))\n"
        "        else:\n"
        "            st.append(int(t))\n"
        "    return st[-1]\n"
        "```",
    ),
    (
        "shortest_path(",
        "```python\n"
        "import heapq\n"
        "def shortest_path(n, edges, src, dst):\n"
        "    adj = [[] for _ in range(n)]\n"
        "    for u, v, w in edges:\n"
        "        adj[u].append((v, w))\n"
        "    dist = [10**18] * n\n"
        "    dist[src] = 0\n"
        "    pq = [(0, src)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d != dist[u]: continue\n"
        "        if u == dst: return d\n"
        "        for v, w in adj[u]:\n"
        "            if d + w < dist[v]:\n"
        "                dist[v] = d + w\n"
        "                heapq.heappush(pq, (dist[v], v))\n"
        "    return -1\n"
        "```",
    ),
    (
        "is_valid_json_brackets(",
        "```python\n"
        "def is_valid_json_brackets(s):\n"
        "    st = []\n"
        "    pairs = {')': '(', ']': '[', '}': '{'}\n"
        "    in_str = False\n"
        "    esc = False\n"
        "    for ch in s:\n"
        "        if in_str:\n"
        "            if esc: esc = False\n"
        "            elif ch == '\\\\': esc = True\n"
        "            elif ch == '\"': in_str = False\n"
        "            continue\n"
        "        if ch == '\"': in_str = True\n"
        "        elif ch in '([{': st.append(ch)\n"
        "        elif ch in ')]}':\n"
        "            if not st or st.pop() != pairs[ch]: return False\n"
        "    return not in_str and not st\n"
        "```",
    ),
    (
        "covered_at_least_k(",
        "```python\n"
        "def covered_at_least_k(intervals, k):\n"
        "    if k <= 0:\n"
        "        return 0\n"
        "    ev = []\n"
        "    for a, b in intervals:\n"
        "        if a < b:\n"
        "            ev.append((a, 1))\n"
        "            ev.append((b, -1))\n"
        "    ev.sort()\n"
        "    cov = 0\n"
        "    ans = 0\n"
        "    prev = None\n"
        "    for x, d in ev:\n"
        "        if prev is not None and cov >= k and x > prev:\n"
        "            ans += x - prev\n"
        "        cov += d\n"
        "        prev = x\n"
        "    return ans\n"
        "```",
    ),
    (
        "eval_expr(",
        "```python\n"
        "def eval_expr(s):\n"
        "    toks, i, n = [], 0, len(s)\n"
        "    while i < n:\n"
        "        if s[i].isspace(): i += 1\n"
        "        elif s[i:i+2] in ('**', '//'): toks.append(s[i:i+2]); i += 2\n"
        "        elif s[i] in '+-*()/': toks.append(s[i]); i += 1\n"
        "        else:\n"
        "            j = i\n"
        "            while j < n and s[j].isdigit(): j += 1\n"
        "            toks.append(s[i:j]); i = j\n"
        "    pos = [0]\n"
        "    def peek(): return toks[pos[0]] if pos[0] < len(toks) else None\n"
        "    def expr():\n"
        "        v = term()\n"
        "        while peek() in ('+', '-'):\n"
        "            op = toks[pos[0]]; pos[0] += 1\n"
        "            r = term()\n"
        "            v = v + r if op == '+' else v - r\n"
        "        return v\n"
        "    def term():\n"
        "        v = unary()\n"
        "        while peek() in ('*', '//'):\n"
        "            op = toks[pos[0]]; pos[0] += 1\n"
        "            r = unary()\n"
        "            v = v * r if op == '*' else v // r\n"
        "        return v\n"
        "    def unary():\n"
        "        if peek() in ('+', '-'):\n"
        "            op = toks[pos[0]]; pos[0] += 1\n"
        "            return unary() if op == '+' else -unary()\n"
        "        return power()\n"
        "    def power():\n"
        "        v = atom()\n"
        "        if peek() == '**':\n"
        "            pos[0] += 1\n"
        "            return v ** unary()\n"
        "        return v\n"
        "    def atom():\n"
        "        if peek() == '(':\n"
        "            pos[0] += 1; v = expr(); pos[0] += 1; return v\n"
        "        v = int(toks[pos[0]]); pos[0] += 1; return v\n"
        "    return expr()\n"
        "```",
    ),
    (
        "lex_topo(",
        "```python\n"
        "import heapq\n"
        "def lex_topo(n, edges):\n"
        "    adj = [set() for _ in range(n)]\n"
        "    indeg = [0] * n\n"
        "    for u, v in edges:\n"
        "        if v not in adj[u]:\n"
        "            adj[u].add(v)\n"
        "            indeg[v] += 1\n"
        "    pq = [i for i in range(n) if indeg[i] == 0]\n"
        "    heapq.heapify(pq)\n"
        "    out = []\n"
        "    while pq:\n"
        "        u = heapq.heappop(pq)\n"
        "        out.append(u)\n"
        "        for v in adj[u]:\n"
        "            indeg[v] -= 1\n"
        "            if indeg[v] == 0: heapq.heappush(pq, v)\n"
        "    return out if len(out) == n else []\n"
        "```",
    ),
    (
        "full_match(",
        "```python\n"
        "from functools import lru_cache\n"
        "def full_match(text, pattern):\n"
        "    atoms, i = [], 0\n"
        "    while i < len(pattern):\n"
        "        ch = pattern[i]\n"
        "        q = pattern[i+1] if i + 1 < len(pattern) and pattern[i+1] in '*+?' else ''\n"
        "        atoms.append((ch, q))\n"
        "        i += 2 if q else 1\n"
        "    @lru_cache(None)\n"
        "    def dp(ti, ai):\n"
        "        if ai == len(atoms): return ti == len(text)\n"
        "        ch, q = atoms[ai]\n"
        "        m = ti < len(text) and ch in (text[ti], '.')\n"
        "        if q == '*': return dp(ti, ai+1) or (m and dp(ti+1, ai))\n"
        "        if q == '+': return m and (dp(ti+1, ai+1) or dp(ti+1, ai))\n"
        "        if q == '?': return dp(ti, ai+1) or (m and dp(ti+1, ai+1))\n"
        "        return m and dp(ti+1, ai+1)\n"
        "    return dp(0, 0)\n"
        "```",
    ),
    (
        "min_window_subseq(",
        "```python\n"
        "def min_window_subseq(s, t):\n"
        "    if not t: return ''\n"
        "    m, n = len(s), len(t)\n"
        "    dp = [-1] * n\n"
        "    best = ''\n"
        "    for i, ch in enumerate(s):\n"
        "        for j in range(n - 1, 0, -1):\n"
        "            if ch == t[j] and dp[j - 1] != -1:\n"
        "                dp[j] = dp[j - 1]\n"
        "        if ch == t[0]: dp[0] = i\n"
        "        if dp[-1] != -1:\n"
        "            cand = s[dp[-1]:i + 1]\n"
        "            if not best or len(cand) < len(best):\n"
        "                best = cand\n"
        "    return best\n"
        "```",
    ),
    (
        "LRUTTLCache(",
        "```python\n"
        "from collections import OrderedDict\n"
        "class LRUTTLCache:\n"
        "    def __init__(self, capacity):\n"
        "        self.c = capacity\n"
        "        self.d = OrderedDict()\n"
        "    def _purge(self, now):\n"
        "        for k in [k for k, (_, exp) in self.d.items() if now >= exp]:\n"
        "            del self.d[k]\n"
        "    def get(self, key, now):\n"
        "        if key not in self.d: return -1\n"
        "        val, exp = self.d[key]\n"
        "        if now >= exp:\n"
        "            del self.d[key]\n"
        "            return -1\n"
        "        self.d.move_to_end(key)\n"
        "        return val\n"
        "    def put(self, key, value, now, ttl):\n"
        "        if self.c <= 0: return\n"
        "        if key in self.d:\n"
        "            self.d.move_to_end(key)\n"
        "            self.d[key] = (value, now + ttl)\n"
        "            return\n"
        "        self._purge(now)\n"
        "        if len(self.d) >= self.c:\n"
        "            self.d.popitem(last=False)\n"
        "        self.d[key] = (value, now + ttl)\n"
        "```",
    ),
]


def _synth_tokens(prompt_text: str, max_tokens: int, seed: int, temp: float) -> str:
    n_words = max(8, min(max_tokens, 64))
    vocab = [
        "def", "step", "buffer", "index", "cache", "prefix", "mask", "state",
        "value", "token", "stream", "batch", "layer", "router", "expert", "return",
    ]
    base_seed = seed if temp > 0.0 else 0
    digest = hashlib.sha256(f"{base_seed}:{prompt_text[:256]}".encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "big")
    words = [f"{vocab[(i + offset) % len(vocab)]}_{(i + offset) % 17}" for i in range(n_words)]
    return " ".join(words)


def generate_answer(
    prompt_text: str,
    max_tokens: int,
    seed: int,
    temperature: float,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Generate deterministic text or tool_calls matching E2E task specifications."""
    if tools and tool_choice != "none":
        chosen = tools[0]
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            want = tool_choice.get("function", {}).get("name")
            for t in tools:
                if t.get("function", {}).get("name") == want:
                    chosen = t
                    break
        fn = chosen.get("function", {})
        fn_name = fn.get("name", "run_task")
        props = (fn.get("parameters") or {}).get("properties") or {}
        args_obj: dict[str, Any] = {}
        for k, spec in props.items():
            typ = spec.get("type", "string")
            args_obj[k] = 1 if typ == "integer" else (True if typ == "boolean" else f"mock_{k}")
        return "", [{"id": "call_mock_0", "type": "function", "function": {"name": fn_name, "arguments": json.dumps(args_obj)}}]

    # Needle checks (support LAB-KEY, PASS-, BOT-, and generic passphrase)
    m_key = re.search(r"(LAB-KEY-[A-F0-9]{6}-\d+|PASS-[A-F0-9]{6}-\d+|BOT-\d+-[A-Z]+)", prompt_text)
    if m_key and ("passphrase" in prompt_text.lower() or "passkey" in prompt_text.lower() or "code" in prompt_text.lower()):
        return m_key.group(1), []
    m_phrase = re.search(r"secret passphrase is ([A-Za-z0-9_-]+)\.", prompt_text)
    if m_phrase:
        return m_phrase.group(1), []

    # Agentic copy tasks (match the latest AGENTIC_TASK_ID in multi-turn conversations)
    task_matches = re.findall(r"AGENTIC_TASK_ID:\s*(\S+)", prompt_text)
    if task_matches:
        tid = task_matches[-1]
        if tid == "edit_file_json_py":
            return json.dumps({"tool": "edit_file", "path": "src/router.py", "old_string": "k = 4", "new_string": "k = 8"}), []
        if tid == "edit_file_json_zig":
            return json.dumps({"tool": "edit_file", "path": "zig/src/qwen4.zig", "old_string": "const k = 4;", "new_string": "const k = 8;"}), []
        if tid == "write_file_json_py":
            return json.dumps({"tool": "write_file", "path": "src/helper.py", "content": "def helper(x):\n    return x + 1\n"}), []
        if tid == "write_file_json_zig":
            return json.dumps({"tool": "write_file", "path": "zig/src/helper.zig", "content": "pub fn addOne(x: i32) i32 { return x + 1; }\n"}), []
        if tid == "diff_patch_py":
            return "--- a/src/router.py\n+++ b/src/router.py\n@@ -1,2 +1,2 @@\n-top_k = 4\n+top_k = 8\n", []
        if tid == "diff_patch_zig":
            return "--- a/zig/src/qwen4.zig\n+++ b/zig/src/qwen4.zig\n@@ -1,2 +1,2 @@\n-const top_k: usize = 4;\n+const top_k: usize = 8;\n", []
        if tid == "code_refactor_py":
            return "```python\ndef score_batch(items: list[int]) -> int:\n    return sum(x * 2 for x in items if x > 0)\n```", []
        if tid == "code_refactor_zig":
            return "```zig\npub fn scoreBatch(items: []const i32) i32 {\n    var acc: i32 = 0;\n    for (items) |x| { if (x > 0) acc += x * 2; }\n    return acc;\n}\n```", []

    for needle, ans in _MATH_ANSWERS:
        if needle in prompt_text:
            return ans, []
    for needle, ans in _HARD20_MATH:
        if needle in prompt_text:
            return ans, []
    for needle, code in _CODE_SOLUTIONS:
        if needle in prompt_text:
            return code, []

    if "Reply with one word: OK" in prompt_text or "Reply OK." in prompt_text or "Say OK." in prompt_text:
        return "OK", []
    return _synth_tokens(prompt_text, max_tokens, seed, temperature), []
