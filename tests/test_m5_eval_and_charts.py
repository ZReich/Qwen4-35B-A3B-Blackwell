#!/usr/bin/env python3
"""Unit tests for M5 Graduation Gate evaluator, top-5 overlap, negative controls, and chart generator."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import m5_generate_charts as mc  # noqa: E402
import m5_graduation_eval as mge  # noqa: E402
import quant_sm120_eval_gate as eg  # noqa: E402
from mock_server import EphemeralMockServer  # noqa: E402


class TestM5EvalAndCharts(unittest.TestCase):
    def test_eval_gate_top5_overlap_and_negative_controls(self) -> None:
        ref = np.array([[10.0, 9.0, 8.0, 7.0, 6.0, 1.0, 0.5, 0.0, -1.0, -2.0]], dtype=np.float64)
        # 1. Identical logits -> 100% STT, 100% top-5 overlap, Jaccard 1.0
        same = eg._kld_and_stt(ref, ref.copy())
        self.assertEqual(same["top_5_overlap_pct"], 100.0)
        self.assertEqual(same["top_5_jaccard"], 1.0)
        self.assertEqual(same["cand_top1_in_ref_top5_pct"], 100.0)
        self.assertEqual(same["ref_top1_in_cand_top5_pct"], 100.0)

        # 2. Negative control: shifted/disjoint logits -> 0% overlap, KLD blows up
        shifted = np.array([[-2.0, -1.0, 0.0, 0.5, 1.0, 10.0, 9.0, 8.0, 7.0, 6.0]], dtype=np.float64)
        bad = eg._kld_and_stt(ref, shifted)
        self.assertEqual(bad["top_5_overlap_pct"], 0.0)
        self.assertEqual(bad["top_5_jaccard"], 0.0)
        self.assertEqual(bad["cand_top1_in_ref_top5_pct"], 0.0)
        self.assertGreater(bad["kld_mean"], 1.0)

        # 3. Partial overlap: 3 shared ({0,1,2}), cand argmax=1 is in ref top-5
        partial = np.array([[8.5, 10.0, 7.5, -1.0, -2.0, 9.0, 6.5, 0.0, 0.5, 1.0]], dtype=np.float64)
        part_res = eg._kld_and_stt(ref, partial)
        self.assertEqual(part_res["top_5_overlap_pct"], 60.0)
        self.assertAlmostEqual(part_res["top_5_jaccard"], round(3.0 / 7.0, 6), places=6)
        self.assertEqual(part_res["cand_top1_in_ref_top5_pct"], 100.0)

        # 4. Negative control: shuffled MoE router layer fails Router Jaccard < 0.90
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rng = np.random.default_rng(7)
            layers, toks, top_k = 4, 16, 8
            arr_ref = np.zeros((layers, toks, top_k), dtype=np.int32)
            for l in range(layers):
                for t in range(toks):
                    arr_ref[l, t] = rng.choice(256, size=top_k, replace=False)
            arr_cand = arr_ref.copy()
            for t in range(toks):
                arr_cand[2, t] = rng.choice(256, size=top_k, replace=False)
            p_ref = d / "router_ref.bin"
            p_cand = d / "router_cand.bin"
            for p, a in [(p_ref, arr_ref), (p_cand, arr_cand)]:
                with p.open("wb") as f:
                    f.write(struct.pack("<3I", layers, toks, top_k))
                    f.write(a.tobytes())
            rj = eg._router_jaccard(p_ref, p_cand)
            self.assertEqual(rj["min_layer"], 2)
            self.assertLess(rj["min_jaccard"], 0.90)
            self.assertLess(rj["mean_jaccard"], 0.90)
            # Even if 39/40 layers are 1.0, 1 shuffled layer (min_jaccard < 0.25) MUST fail verdict
            one_shuffled = {"mean_jaccard": 0.975, "min_jaccard": rj["min_jaccard"], "min_layer": 2}
            v_fail = mge.evaluate_graduation_verdict(
                {"overall_cap_rate": 0.0, "benchmarks": {}},
                probes={"overall": {"kld_net": 0.01, "same_top_token_pct": 99.0}, "router_top8": one_shuffled},
            )
            self.assertEqual(v_fail["status"], "QUALITY_FAIL")

    def test_m5_graduation_eval_graders_and_verdicts(self) -> None:
        # AIME \boxed{} only
        ok, _ = mge.grade_aime_response("Reasoning... \\boxed{049}", "49")
        self.assertTrue(ok)
        bad, _ = mge.grade_aime_response("The answer is 49.", "49")
        self.assertFalse(bad)

        # GPQA multiple choice
        self.assertTrue(mge.grade_gpqa_response("Therefore \\boxed{C}", "C")[0])
        self.assertTrue(mge.grade_gpqa_response("Answer: B", "B")[0])
        self.assertFalse(mge.grade_gpqa_response("Answer: A", "B")[0])

        # LCB stdin + functional
        stdin_item = {
            "public_test_cases": [{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}],
            "private_test_cases": [],
            "metadata": {},
        }
        self.assertTrue(mge.grade_lcb_solution("a, b = map(int, input().split())\nprint(a + b)\n", stdin_item)[0])
        self.assertFalse(mge.grade_lcb_solution("print(0)\n", stdin_item)[0])

        func_item = {
            "public_test_cases": [{"input": "[1, 2, 3]\n4", "output": "10", "testtype": "functional"}],
            "private_test_cases": [],
            "metadata": {"func_name": "solve"},
        }
        self.assertTrue(mge.grade_lcb_solution("class Solution:\n    def solve(self, xs, k):\n        return sum(xs) + k\n", func_item)[0])

        # HumanEval+ (including indented EvalPlus $_CONTRACT_$ which must not be prepended at module top-level)
        he_item = {
            "prompt": "def add_k(x: int, k: int) -> int:\n    pass\n",
            "entry_point": "add_k",
            "canonical_solution": "def add_k(x: int, k: int) -> int:\n    return x + k\n",
            "base_input": [[1, 2]],
            "plus_input": [[10, -3]],
            "atol": 1e-6,
            "contract": "\n    assert isinstance(x, int) # $_CONTRACT_$\n",
        }
        self.assertTrue(mge.grade_humaneval_plus_solution("def add_k(x: int, k: int) -> int:\n    return x + k\n", he_item)[0])
        self.assertFalse(mge.grade_humaneval_plus_solution("def add_k(x: int, k: int) -> int:\n    return x + abs(k)\n", he_item)[0])

        # BFCL (nested schema types, nested dict/list GT, optional omitted params, XML fallback)
        bfcl_item = {
            "function": [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}],
            "ground_truth": [{"get_weather": {"city": ["Boston"]}}],
            "is_irrelevance": False,
        }
        self.assertTrue(mge.grade_bfcl_response({"tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city": "Boston"}'}}]}, bfcl_item)[0])
        self.assertFalse(mge.grade_bfcl_response({"tool_calls": []}, bfcl_item)[0])

        bfcl_nested_item = {
            "function": [{
                "name": "db.query",
                "parameters": {
                    "type": "dict",
                    "required": ["user_id", "info"],
                    "properties": {
                        "user_id": {"type": "integer"},
                        "rate": {"type": "float"},
                        "tags": {"type": "tuple", "items": {"type": "any"}},
                        "info": {"type": "dict", "properties": {"name": {"type": "string"}}},
                    },
                },
            }],
            "ground_truth": [{"db.query": {"user_id": [7], "rate": [0.5], "info": [{"name": ["Alice"], "opt": ["x", ""]}]}}],
            "is_irrelevance": False,
        }
        norm_tools = mge._bfcl_openai_tools(bfcl_nested_item["function"])
        p = norm_tools[0]["function"]["parameters"]
        self.assertEqual(p["type"], "object")
        self.assertEqual(p["properties"]["rate"]["type"], "number")
        self.assertEqual(p["properties"]["tags"]["type"], "array")
        self.assertNotIn("type", p["properties"]["tags"]["items"])
        self.assertEqual(p["properties"]["info"]["type"], "object")
        self.assertTrue(
            mge.grade_bfcl_response(
                {"tool_calls": [{"function": {"name": "db_query", "arguments": '{"user_id": 7, "info": {"name": "Alice"}}'}}]},
                bfcl_nested_item,
            )[0]
        )
        self.assertTrue(
            mge.grade_bfcl_response(
                {"content": "<function=db_query>\n<parameter=user_id>7</parameter>\n<parameter=info>{\"name\": \"Alice\"}</parameter>\n</function>"},
                bfcl_nested_item,
            )[0]
        )

        # JSON-40
        schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": False}
        self.assertTrue(mge.grade_json40_response('{"x": 7}', schema)[0])
        self.assertFalse(mge.grade_json40_response('{"x": "bad"}', schema)[0])

        # Diff-40
        base_files = {"a.py": "VAL = 1\n"}
        good_diff = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-VAL = 1\n+VAL = 2\n"
        self.assertTrue(mge.grade_diff40_response(good_diff, base_files, [{"file": "a.py", "contains": "VAL = 2"}])[0])
        self.assertFalse(mge.grade_diff40_response("not a diff", base_files)[0])

        # Verdicts (Quality Pass / Warn / Fail / Budget Pass)
        ref_res = {
            "overall_cap_rate": 0.01,
            "benchmarks": {
                "aime24": {"passed": 20, "total": 30, "details": [{"id": f"a{i}", "ok": i < 20} for i in range(30)]},
                "needle256k": {"passed": 8, "total": 8, "details": [{"id": f"n{i}", "ok": True} for i in range(8)]},
            },
        }
        cand_ok = {
            "overall_cap_rate": 0.02,
            "benchmarks": {
                "aime24": {"passed": 20, "total": 30, "details": [{"id": f"a{i}", "ok": i < 20} for i in range(30)]},
                "needle256k": {"passed": 8, "total": 8, "details": [{"id": f"n{i}", "ok": True} for i in range(8)]},
            },
        }
        probes_pass = {"overall": {"kld_net": 0.02, "same_top_token_pct": 95.0}, "router_top8": {"mean_jaccard": 0.94}, "gdn_state": {"prompt_0": {"mean_rel_rms": 0.01}, "prompt_1": {"mean_rel_rms": 0.03}}}
        self.assertEqual(mge.evaluate_graduation_verdict(cand_ok, ref_res=ref_res, probes=probes_pass)["status"], "QUALITY_PASS")

        probes_warn = {"overall": {"kld_net": 0.07, "same_top_token_pct": 89.0}, "router_top8": {"mean_jaccard": 0.91}}
        self.assertEqual(mge.evaluate_graduation_verdict(cand_ok, ref_res=ref_res, probes=probes_warn)["status"], "QUALITY_WARN")

        cand_cap_fail = dict(cand_ok, overall_cap_rate=0.08)
        self.assertEqual(mge.evaluate_graduation_verdict(cand_cap_fail, ref_res=ref_res, probes=probes_pass)["status"], "QUALITY_FAIL")

        probes_budget = {"overall": {"kld_net": 0.14, "same_top_token_pct": 87.0}, "router_top8": {"mean_jaccard": 0.84}, "gdn_state": {"prompt_1": {"mean_rel_rms": 0.10}}}
        same_size_probes = {"overall": {"kld_net": 0.18}}
        self.assertEqual(
            mge.evaluate_graduation_verdict(
                cand_ok, ref_res=ref_res, probes=probes_budget, is_budget_arm=True, same_size_ref_probes=same_size_probes
            )["status"],
            "BUDGET_PASS",
        )

    def test_m5_graduation_eval_end_to_end_with_mock_server(self) -> None:
        with tempfile.TemporaryDirectory() as td, EphemeralMockServer() as srv:
            d = Path(td)
            ds = d / "datasets"
            pr = d / "probes"
            ds.mkdir()
            pr.mkdir()
            (ds / "aime24.jsonl").write_text(json.dumps({"id": "a0", "problem": "Compute 1+1", "answer": "2"}) + "\n", encoding="utf-8")
            (ds / "gpqa_diamond.jsonl").write_text(
                json.dumps({"id": "g0", "question": "Pick A", "choices": {"A": "yes", "B": "no", "C": "no", "D": "no"}, "gold_letter": "A"}) + "\n",
                encoding="utf-8",
            )
            (ds / "json_40.jsonl").write_text(
                json.dumps({"id": "j0", "prompt": "Return x=1", "schema": {"type": "object", "properties": {"x": {"type": "integer"}}}}) + "\n",
                encoding="utf-8",
            )
            (pr / "needle_256k_8x.json").write_text(
                json.dumps({"needles": [{"id": "n0", "depth": 0.5, "secret": "amber-anchor-1234", "prompt": "Passkey is amber-anchor-1234."}]}) + "\n",
                encoding="utf-8",
            )
            out_ref = d / "ref.json"
            out_cand = d / "cand.json"
            orig_argv = sys.argv
            try:
                sys.argv = [
                    "m5_graduation_eval.py",
                    "--base-url", srv.base_url,
                    "--datasets-dir", str(ds),
                    "--probes-dir", str(pr),
                    "--benchmarks", "aime24,gpqa,json40,needle256k",
                    "--out-json", str(out_ref),
                ]
                self.assertEqual(mge.main(), 0)
                sys.argv = [
                    "m5_graduation_eval.py",
                    "--base-url", srv.base_url,
                    "--datasets-dir", str(ds),
                    "--probes-dir", str(pr),
                    "--benchmarks", "aime24,gpqa,json40,needle256k",
                    "--ref-json", str(out_ref),
                    "--out-json", str(out_cand),
                ]
                self.assertEqual(mge.main(), 0)
            finally:
                sys.argv = orig_argv
            cand = json.loads(out_cand.read_text(encoding="utf-8"))
            self.assertEqual(cand["overall_total"], 4)
            self.assertEqual(cand["paired_mcnemar"]["total_paired"], 4)
            self.assertEqual(cand["paired_mcnemar"]["n_10_degraded"], 0)

    def test_m5_generate_charts_outputs_png_and_svg(self) -> None:
        if mc.plt is None:
            self.skipTest("matplotlib not installed in local CPU test environment")
        payload = {
            "benchlab_arms": [
                {"label": "FP8 Ref", "kind": "ours_ref", "eta_0": 0.002, "kld_net": 0.0, "stt_pct": 99.5, "top5_pct": 100.0, "n_10": 0, "gdn_32k_rms": 0.0, "vram_gib": 38.5, "ple_gib": 20.5, "tok_s_1x": 328.69},
                {"label": "EXL3-3090-v1", "kind": "ours_best", "eta_0": 0.002, "kld_net": 0.035, "stt_pct": 94.0, "top5_pct": 99.0, "n_10": 4, "gdn_32k_rms": 0.04, "vram_gib": 21.8, "ple_gib": 20.5, "tok_s_1x": 291.87},
                {"label": "Unprotected Control", "kind": "control_bad", "eta_0": 0.002, "kld_net": 0.168, "stt_pct": 86.7, "top5_pct": 95.0, "n_10": 15, "gdn_32k_rms": 0.19, "vram_gib": 21.8, "ple_gib": 20.5, "tok_s_1x": 276.0},
            ],
            "benchlab_subtitle": "Synthetic unit-test payload",
            "speed_climb": {
                "sm_120": {"ceiling_tok_s": 350.0, "stages": [{"label": "M2", "tok_s_1x": 39.2}, {"label": "FN-2+", "tok_s_1x": 300.1}, {"label": "B5", "tok_s_1x": 328.7}]},
                "sm_121": {"ceiling_tok_s": 85.0, "stages": [{"label": "M4", "tok_s_1x": 16.5}, {"label": "TB", "tok_s_1x": 65.8}, {"label": "B5", "tok_s_1x": 68.3}]},
            },
            "public_parity": {
                "sm_120": [{"label": "Ours 300W", "tok_s_1x": 328.7, "kind": "ours_best"}, {"label": "Pub 600W", "tok_s_1x": 242.4, "kind": "published"}],
                "sm_121": [{"label": "Ours GB10", "tok_s_1x": 68.3, "kind": "ours_best"}, {"label": "Pub GB10", "tok_s_1x": 53.6, "kind": "published"}],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            files = mc.generate_all_charts(payload, Path(td))
            self.assertEqual(len(files), 6)
            for p in files:
                self.assertTrue(p.is_file(), f"Missing {p}")
                self.assertGreater(p.stat().st_size, 500)
                if p.suffix == ".png":
                    self.assertEqual(p.read_bytes()[:4], b"\x89PNG")
                elif p.suffix == ".svg":
                    self.assertIn("<svg", p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
