# E2E Test Suite Ready

## Test Runner
- Offline / CI command (`pytest`): `python -m pytest tests/ -v`
- Offline / CI command (`unittest` stdlib): `python -m unittest discover -s tests -p "test_*.py" -v`
- Standalone offline CLI validation: `python tests/e2e_runner.py --mock-server`
- Live M5 verification & 4-leg A-B-B-A command:
  `python tests/e2e_runner.py --base-url http://127.0.0.1:8881 --candidate-url http://127.0.0.1:8882 --platform sm120 --power-limit-w 300.0 --json-out results/e2e_abba.json`
- Expected: all tests pass with exit code `0` (`118/118` offline tests verified; live M5 `sm_120` & `sm_121` execution runs after M3 & M4 complete)

## Coverage Summary
| Tier | Count | Description |
|------|------:|-------------|
| 1. Feature Coverage | 40 | Isolated happy-path tests across all 7 feature areas (`6+6+6+5+5+6+6`, >=5 per feature) |
| 2. Boundary & Corner | 45 | BVA, corner cases, graceful HTTP 4xx/501 errors, fault-injection (`8+6+5+5+5+8+8`, >=5 per feature) |
| 3. Cross-Feature | 12 | Pairwise combinations (prefix cache + agentic + sampled/thinking, streams + power, `sm_120`/`sm_121` flags, `EXP-224`) |
| 4. Real-World Application | 9 | Multi-turn coding/needle/quality/hygiene workloads + 4-leg `A1->B1->B2->A2` driver + Candidate-B & CLI gates |
| Pre-existing Repo Unit Tests | 12 | `test_roofline.py` (6) + `test_privacy_check.py` (6) |
| **Total** | **118** | **106 E2E Tier 1–4 tests + 12 repo unit tests (118/118 PASS)** |

## Feature Checklist
| Feature | Tier 1 | Tier 2 | Tier 3 | Tier 4 |
|---------|:------:|:------:|:------:|:------:|
| 1. Serving & OpenAI HTTP/SSE Discovery Contract | 6 | 8 | ✓ | ✓ |
| 2. Pillar 1: Decode (`C1/C2/C3/S1/S2/DEC_GEO`, `P1..P3/T3`) | 6 | 6 | ✓ | ✓ |
| 3. Pillar 2: Agentic Coding (`code_refactor`, `edit_file_json`, `write_file_json`, `diff_patch`, tool-calling) | 6 | 5 | ✓ | ✓ |
| 4. Pillar 3: Prefill (`16k/32k/64k/128k`) & Prefix Reuse (`>=90%`) | 5 | 5 | ✓ | ✓ |
| 5. Pillar 4: Long-Context Needles (`135k/262k/512k/1M` + Turn-2 cached) | 5 | 5 | ✓ | ✓ |
| 6. Pillar 5: Quality (`Math >= baseline`, `Code == 100%`, `Hard-20`), Exactness & `EXP-224` | 6 | 8 | ✓ | ✓ |
| 7. Pillar 6: Power (`<=300.00 W`), Build Hygiene (`0 B` spills, `lean_check`), Privacy/LF, `sm_120`/`sm_121` & A-B-B-A | 6 | 8 | ✓ | ✓ |

## Verification Gate (Iteration 2)
- `teamwork_reviewer_e2e_r2`: **APPROVE** (`118/118` `pytest` & `unittest`, `e2e_runner.py --mock-server` PASS, `privacy_check.py` PASS)
- `teamwork_challenger_e2e_r2`: **CONFIRM** (all 6 adversarial probes, Candidate-B mutant rejections, `sys.exit(0)` sentinel defense, math/Hard-20 ground truths PASS)
- `teamwork_auditor_e2e_r2`: **CLEAN** (`0` facades/stubs, `0` CRLF, `0` privacy leaks, max `.py` `579 <= 600` lines, `54/54` target-scoped `pytest` PASS)
