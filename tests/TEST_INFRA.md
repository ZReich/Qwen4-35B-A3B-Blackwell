# E2E Test Infra: Qwen4-35B-A3B-Blackwell

## Test Philosophy
- **Opaque-box, requirement-driven**: Derived strictly from `ORIGINAL_REQUEST.md`, `PROJECT.md § Feature Inventory`, and the TensorFold OpenAI-compatible HTTP serving contract (`/health`, `/v1/models`, `/tokenize`, `/detokenize`, `/apply-template`, `/v1/chat/completions`, `/v1/completions`), with **zero** dependency on internal Zig/CUDA implementation details.
- **Zero-dependency Python 3.10+ stdlib core**: Runnable both via `python -m pytest` and `python -m unittest` (plus standalone CLI runners) without requiring external packages like `openai`.
- **Offline Mock-First + Live Target Parity**: Defaults to an in-process `EphemeralMockServer` (`127.0.0.1:0` `ThreadingHTTPServer`) implementing the full TensorFold OpenAI/SSE/error/telemetry contract so CI and pre-M5 gates validate every assertion offline without touching GPUs or interrupting live serving ports (`8888`/`8890`); switches seamlessly to live `sm_120` (`8881`/`8882`) or `sm_121` (`8888`) targets via `--base-url` / `--candidate-url` / `TF_E2E_URL`.
- **Methodology**: Category-Partition + Boundary Value Analysis (BVA) + Pairwise Combinatorial Testing + Real-World Application Workloads.
- **Privacy & Hygiene**: Pure LF (`0` CRLF) across all files; `0` hardcoded home paths (`<lin-home>/...`, `<mac-users>/...`, `<win-users>/...`), `0` non-loopback IPv4 literals, `0` personal emails. All endpoints, model IDs, SSH aliases, and power caps are parameterized via CLI flags and environment variables.

## Feature Inventory
Every user-facing requirement and acceptance pillar in `ORIGINAL_REQUEST.md` (`R1..R4`) and `PROJECT.md` (`Features 1–18`) maps to our 4-tier E2E test suite:

| # | Feature / Pillar | Source (requirement) | Tier 1 | Tier 2 | Tier 3 | Tier 4 |
|---|---|---|---:|---:|:---:|:---:|
| 1 | Serving & OpenAI HTTP/SSE Discovery Contract | `R2`, `PROJECT.md § Interface Contracts` | 5 | 8 | ✓ | ✓ |
| 2 | Pillar 1: Decode Throughput (`C1/C2/C3/S1/S2/DEC_GEO`, `P1..P3/T3`) | `R2`, `R3` | 6 | 5 | ✓ | ✓ |
| 3 | Pillar 2: Agentic Coding (`code_refactor`, `edit_file_json`, `write_file_json`, `diff_patch`, tool-calling) | `R2`, `R3` | 6 | 5 | ✓ | ✓ |
| 4 | Pillar 3: Prefill (`16k/32k/64k/128k`) & Prefix Reuse (`>=90%`) | `R2`, `R3` | 5 | 5 | ✓ | ✓ |
| 5 | Pillar 4: Long-Context Needles (`135k/262k/512k/1M` + Turn-2 cached) | `R2`, `R3` | 5 | 5 | ✓ | ✓ |
| 6 | Pillar 5: Quality (`Math >= baseline`, `Code == 100%`, `Hard-20`), Exactness & `EXP-224` | `R2`, `R3`, `Acceptance` | 6 | 5 | ✓ | ✓ |
| 7 | Pillar 6: Power (`<=300.00 W`), Build Hygiene (`0 B` spills, `lean_check`), Privacy/LF, `sm_120`/`sm_121` Parity & A-B-B-A | `R1..R4`, `Acceptance` | 6 | 6 | ✓ | ✓ |

## Test Architecture
- **Test Runner & Entry Points**:
  - `python -m pytest tests/ -q` (runs full offline 4-tier suite against ephemeral loopback mock server on `127.0.0.1:0`, zero GPU usage)
  - `python -m unittest discover -s tests -p "test_*.py"` (stdlib fallback runner, zero third-party deps required)
  - `python tests/e2e_runner.py --mock-server` (full offline CLI validation + JSON summary emission)
  - `python tests/e2e_runner.py --base-url http://127.0.0.1:8881 --candidate-url http://127.0.0.1:8882 --platform sm120 --power-limit-w 300.0` (live M5 verification & 4-leg A-B-B-A execution)
- **Parameterization (CLI & Env Vars)**:
  - `--base-url` / `TF_E2E_URL` (default `http://127.0.0.1:8881`, normalizes optional `/v1`)
  - `--candidate-url` / `TF_E2E_CANDIDATE_URL` (default `http://127.0.0.1:8882`)
  - `--fresh-url` / `TF_E2E_FRESH_URL` (optional uncached endpoint for `fresh_vs_resumed`)
  - `--model` / `TF_E2E_MODEL` (auto-discovers from `GET /v1/models` if unset)
  - `--api-key` / `TF_E2E_API_KEY` (optional Bearer token)
  - `--platform` / `TF_E2E_PLATFORM` (`mock | sm120 | sm121`)
  - `--power-limit-w` / `TF_E2E_POWER_LIMIT_W` (default `300.0`)
  - `--max-context` / `TF_E2E_MAX_CONTEXT` (auto-reads `max_model_len` from `/v1/models`, e.g., `1048576`)
  - `--ssh-host` / `TF_E2E_SSH_HOST` (optional remote telemetry host alias; never hardcoded)
  - `--mock-server` / `TF_E2E_MOCK=1` (explicit offline mock mode; default when no live URL is given in `pytest`)
- **Pass/Fail Semantics**:
  - HTTP/API & Quality suites: exit code `0` iff all assertions pass; malformed inputs must return structured HTTP `400`/`404`/`501` (or SSE `error` + `[DONE]`) without crashing the server.
  - Decode & Agentic benchmarks: compute `DEC_GEO` (`(C1*C2*C3*S1*S2)**(1/5)`), `climb_geo` (9-bucket), `GEO_ALL` (8-task agentic), `GEO_RAW`, `GEO_JSON`, `C1_SHA`, and exact schema validation.
  - Exactness & A-B-B-A Gate: `tensorfold.drafts == body["draft"]`; `token_sha256` match between `draft=True`, `draft=False`, and concurrent streams; `seed != seed+1` negative control; 4-leg `A1 -> B1 -> B2 -> A2` enforces `B1 > A1 and B2 > A2` + `gain_pct > max(noise_pct, min_gain_pct)` + zero `C1_SHA` drift for lossless changes.
  - Power & Hygiene: `power_limit_w <= 300.00` and `power_draw_w <= 300.00`; `0` CRLF bytes; `0` privacy leaks; `0` `lean_check` errors; `0 B` stack/spills across `sm_80..sm_121a`.
- **Directory Layout (`tests/`)**:
  - `tests/TEST_INFRA.md` — local copy of this test architecture specification
  - `tests/TEST_READY.md` — suite readiness & coverage summary
  - `tests/conftest.py` — pytest configuration, CLI option registration, mock server fixtures
  - `tests/e2e_client.py` — zero-dependency stdlib OpenAI-compatible HTTP/SSE/telemetry client + URL normalization
  - `tests/mock_server.py` — `EphemeralMockServer` (`127.0.0.1:0`) faithfully implementing TensorFold OpenAI, `/health`, `/tokenize`, `/detokenize`, `/apply-template`, SSE, `tensorfold`/`speculative` metadata, and fault-injection modes
  - `tests/hygiene.py` — pure-LF (`0` CRLF), privacy-leak regex scanner, `ledger.jsonl` schema validator, `ptxas` `0 B` spill & `lean_check` / `nvidia-smi` telemetry parsers
  - `tests/suites/` — self-contained opaque-box prompt & oracle packs (zero external home paths):
    - `tests/suites/decode_prefill.py` (`C1/C2/C3/S1/S2/P1..P3/T3` + `16k..128k` salted prefill + prefix reuse)
    - `tests/suites/agentic_copy.py` (8 self-contained fixtures for `code_refactor`, `edit_file_json`, `write_file_json`, `diff_patch` + tool schemas)
    - `tests/suites/quality_suites.py` (`MATH_SUITE` 10q, `CODE_SUITE` 5q subprocess-verified, `Hard-20` 12 math + 8 code, `EXP-224` `C=3` 2-of-3 race)
    - `tests/suites/needle.py` (parameterized depth & context size `4k..1M` needle generator & Turn-2 cached check)
  - `tests/e2e_runner.py` — unified CLI & 4-leg A-B-B-A verification driver (`--mock-server` / live URLs, `--json-out`)
  - `tests/test_tier1_features.py` — Tier 1 isolated happy-path feature coverage (>=5 per feature area)
  - `tests/test_tier2_boundaries.py` — Tier 2 BVA, edge cases, fault-injection & graceful 4xx error tests (>=5 per feature area)
  - `tests/test_tier3_combinations.py` — Tier 3 pairwise cross-feature combination tests
  - `tests/test_tier4_scenarios.py` — Tier 4 real-world multi-turn scenarios & full A-B-B-A gate verification

## Real-World Application Scenarios (Tier 4)
| # | Scenario | Features Exercised | Complexity |
|---|---|---|---|
| 1 | Multi-turn Agentic Codebase Refactoring & Unified Diff Patching | F1, F3, F4 (`edit_file_json`, `diff_patch`, thinking, prefix reuse) | High |
| 2 | Long-Context Archival Needle Recall + Turn-2 Cached Follow-up | F1, F4, F5 (135k–1M needle, `cached_tokens >= 90%`) | High |
| 3 | High-Reliability Quality & `EXP-224` `C=3` Reasoning Proxy Gate | F1, F6 (`Math`, `Code`, `Hard-20`, `EXP-224` configurable `reasoning_effort`) | High |
| 4 | Full 4-Leg Pinned-Seed A-B-B-A Verification Driver (`A1->B1->B2->A2`) | F2, F3, F4, F5, F6, F7 (6 pillars + `C1_SHA` + regression negative control) | High |
| 5 | Dual-Blackwell Unified Recipe & Telemetry Gate (`sm_120` vs `sm_121`) | F7 (adaptive config parity, `<=300 W`, `roofline.py` ceilings) | Medium |
| 6 | Release Hygiene, Ledger & Pre-Publish Audit Pipeline | F7 (`0` CRLF, `0` privacy leaks, `0 B` spills, `lean_check`, `ledger.jsonl`) | Medium |

## Coverage Thresholds
- Tier 1: >=5 isolated happy-path tests per feature area (>=35 total)
- Tier 2: >=5 boundary/corner/negative tests per feature area (>=35 total)
- Tier 3: pairwise coverage across major feature interactions (>=10 tests)
- Tier 4: >=5 realistic multi-turn application scenarios + 4-leg A-B-B-A driver (>=6 scenarios)
- Total minimum threshold: `11 * 7 + 5 = 82` test cases (target: `>= 85` automated tests)
