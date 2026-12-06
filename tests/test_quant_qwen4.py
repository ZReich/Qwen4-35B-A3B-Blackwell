#!/usr/bin/env python3
"""Unit tests for Qwen4-35B-A3B EXL3 byte budgets, mcg + shared_gu_in contracts, and configs."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import quant_qwen4_common as qqc  # noqa: E402
import quant_qwen4_frontier_ops as qqf  # noqa: E402
import quant_sm120_eval_gate as eg  # noqa: E402


class TestQuantQwen4(unittest.TestCase):
    def test_v1_and_v2_plans_honor_mcg_and_shared_gu_in(self) -> None:
        for name, plan in [("v1", qqc.default_plan_v1()), ("v2", qqc.default_plan_v2())]:
            self.assertEqual(len(plan), 40, f"{name} must cover 40 layers")
            for idx in range(40):
                lb = plan[str(idx)]
                self.assertIn(lb["gate"], (2, 3, 4))
                self.assertEqual(lb["gate"], lb["up"], f"{name} L{idx} violates shared_gu_in")
                self.assertGreaterEqual(lb["down"], lb["gate"], f"{name} L{idx} violates down>=gate")

    def test_layer_moe_bytes_and_invalid_bits(self) -> None:
        # g2u2d2: 256 * (2*(2048*512*2/8 + 5124) + (512*2048*2/8 + 5124)) = 205,274,112 bytes
        b222 = qqc.layer_moe_bytes(2, 2, 2)
        self.assertEqual(b222, 256 * (3 * (262144 + 5124)))
        with self.assertRaises(AssertionError):
            qqc.layer_moe_bytes(2, 3, 3)  # gate != up forbidden
        with self.assertRaises(AssertionError):
            qqc.layer_moe_bytes(1, 1, 2)  # 1-bit forbidden

    def test_vram_budgets_fit_under_24gib(self) -> None:
        for plan in (qqc.default_plan_v1(), qqc.default_plan_v2()):
            for dense_mode, head_mode, ctx, kv_bpp in [
                ("fp8", "fp8", 131072, 3.0),
                ("bf16", "bf16", 131072, 2.25),
                ("exp072a_nvfp4", "exl3_4b", 262144, 2.25),
            ]:
                b = qqc.compute_vram_budget(
                    plan, dense_mode=dense_mode, head_mode=head_mode, ctx=ctx, kv_bpp=kv_bpp
                )
                self.assertTrue(b["fits_24gib"], f"Exceeded 24 GiB: {b}")
                self.assertLessEqual(b["total_vram_gib"], 24.0)
                self.assertEqual(b["components_gib"]["vit_gpu"], 0.0)
                self.assertEqual(b["components_gib"]["ple_table_gpu"], 0.0)

    def test_saved_config_artifacts_match_contract(self) -> None:
        for fn in ("quant_exl3_3090_v1.json", "quant_exl3_3090_v2.json"):
            p = ROOT / "configs" / fn
            self.assertTrue(p.is_file(), f"Missing {p}")
            cfg = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(cfg["architecture"], "Qwen4MoeForConditionalGeneration")
            self.assertEqual(cfg["model_type"], "qwen4_moe")
            self.assertEqual(cfg["quant_method"], "exl3")
            self.assertEqual(cfg["codebook"], "mcg")
            self.assertEqual(cfg["codebook_marker"], "0xcbac1fed")
            self.assertTrue(cfg["shared_gu_in"])
            self.assertEqual(cfg["whole_bits_allowed"], [2, 3, 4])
            for k, bud in cfg["vram_budgets_gib"].items():
                self.assertTrue(bud["fits_24gib"], f"{fn}:{k} exceeds 24 GiB")

    def test_selfquant_composite_loss(self) -> None:
        from quant_qwen4_eval import selfquant_composite_loss

        val = selfquant_composite_loss(kl=0.03, eta_0=0.002, n_10=5, n_tokens=500, j_router=0.96)
        self.assertAlmostEqual(val, 0.043, places=6)

    def test_frontier_bfp15_and_e2m1_and_rebasin_ops(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in local CPU test environment")

        torch.manual_seed(0)
        x = torch.randn(4, 32) * 0.25 + 1.0
        q_bfp = qqf.quantize_bfp15_block32(x)
        q_bf16 = x.bfloat16().float()
        self.assertLess((q_bfp - x).norm().item(), (q_bf16 - x).norm().item() / 20.0)

        w = torch.randn(8, 16)
        w_e2m1 = qqf.snap_ue4m3_e2m1(w)
        self.assertEqual(w_e2m1.shape, w.shape)
        self.assertTrue(torch.isfinite(w_e2m1).all())

        a = torch.randn(64, 16)
        b = a[torch.randperm(64)]
        perm, _ = qqf.signed_match_512(a, b, iters=6)
        self.assertEqual(len(set(perm.tolist())), 64)

    def test_eval_gate_exact_mcnemar_p_large_n_and_validation(self) -> None:
        self.assertEqual(eg._exact_mcnemar_p(0, 0), 1.0)
        self.assertEqual(eg._exact_mcnemar_p(3, 0), 0.25)
        self.assertEqual(eg._exact_mcnemar_p(550, 550), 1.0)
        p_bias = eg._exact_mcnemar_p(600, 500)
        self.assertGreater(p_bias, 0.0)
        self.assertLess(p_bias, 0.01)
        with self.assertRaises(ValueError):
            eg._exact_mcnemar_p(-1, 5)

    def test_eval_gate_kld_and_stt_edge_cases(self) -> None:
        with self.assertRaises(ValueError):
            eg._kld_and_stt(np.empty((0, 8)), np.empty((0, 8)))
        with self.assertRaises(ValueError):
            eg._kld_and_stt(np.zeros((2, 8)), np.zeros((2, 4)))

        ref = np.array([[2.0, 0.0, -1.0, -2.0], [1.0, 0.0, -1.0, -2.0]], dtype=np.float64)
        cand_nan = ref.copy()
        cand_nan[0, 1] = np.nan
        res_nan = eg._kld_and_stt(ref, cand_nan)
        self.assertFalse(res_nan["kld_finite"])
        self.assertIsNone(res_nan["kld_mean"])
        self.assertEqual(res_nan["nan_rows"], 1)

        # -inf in cand where pr == 0 (ref is also -inf) -> finite; where pr > 0 -> inf_rows == 1
        ref_inf = np.array([[2.0, 0.0, -1.0, -np.inf]], dtype=np.float64)
        cand_ok = np.array([[2.0, 0.0, -1.0, -np.inf]], dtype=np.float64)
        res_ok = eg._kld_and_stt(ref_inf, cand_ok)
        self.assertTrue(res_ok["kld_finite"])
        self.assertEqual(res_ok["inf_rows"], 0)
        self.assertAlmostEqual(res_ok["kld_mean"], 0.0, places=6)

        cand_bad = np.array([[2.0, -np.inf, -1.0, -2.0]], dtype=np.float64)
        res_bad = eg._kld_and_stt(ref_inf, cand_bad)
        self.assertFalse(res_bad["kld_finite"])
        self.assertIsNone(res_bad["kld_mean"])
        self.assertEqual(res_bad["inf_rows"], 1)

        cand_tail = ref.copy()
        cand_tail[1, 3] = -3.38953139e38
        res_tail = eg._kld_and_stt(ref, cand_tail)
        self.assertTrue(res_tail["tail_masked_warning"])
        self.assertEqual(res_tail["tail_masked_rows"], 1)
        self.assertGreaterEqual(res_tail["tail_masked_entries"], 1)

    def test_eval_gate_analyze_eval_kld_net_clamp_and_raw(self) -> None:
        vocab = 248320
        n = 2
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ref_f32 = np.zeros((n, vocab), dtype=np.float32)
            ref_f32[:, 0] = 4.0
            cand_f32 = ref_f32.copy()
            cand_f32[:, 1] = 0.5  # tiny difference -> kld_mean ~ 0.001 < eta0=0.05

            ref_u16 = (ref_f32.view(np.uint32) >> 16).astype(np.uint16)
            cand_u16 = (cand_f32.view(np.uint32) >> 16).astype(np.uint16)
            ref_path = d / "ref.bin"
            cand_path = d / "cand.bin"
            ref_u16.tofile(ref_path)
            cand_u16.tofile(cand_path)

            meta_path = d / "meta.json"
            meta_path.write_text(
                json.dumps({"count": n, "targets": [0, 0], "tags": ["eval:p0:0", "eval:p1:0"]}),
                encoding="utf-8",
            )
            out_path = d / "out.json"
            args = argparse.Namespace(
                arm="test_arm",
                meta=str(meta_path),
                ref_logits=str(ref_path),
                cand_logits=str(cand_path),
                eta0=0.05,
                router_ref="",
                router_cand="",
                gdn_ref="",
                gdn_cand="",
                out=str(out_path),
            )
            import contextlib
            import io

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                eg.cmd_analyze_eval(args)
            printed = json.loads(buf.getvalue().strip())
            self.assertIn("eval_108", printed)
            self.assertEqual(printed["eval_108"]["count"], n)
            res = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(res["overall"]["kld_net"], 0.0)
            self.assertLess(res["overall"]["kld_net_raw"], 0.0)
            self.assertEqual(res["slices"]["eval"]["kld_net"], 0.0)
            self.assertLess(res["slices"]["eval"]["kld_net_raw"], 0.0)

    def test_eval_gate_hard20_mcnemar_alignment_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            base = {
                "math_details": [{"idx": 0, "ok": True}, {"idx": 1, "ok": False}],
                "code_details": [{"idx": 0, "ok": True}],
                "hard20_details": [
                    {"id": "P01", "kind": "math", "ok": True},
                    {"id": "P02", "kind": "code", "ok": False},
                ],
            }
            cand = {
                "math_details": [{"idx": 0, "ok": False}, {"idx": 1, "ok": True}],
                "code_details": [{"idx": 0, "ok": True}],
                "hard20_details": [
                    {"id": "P01", "kind": "math", "ok": True},
                    {"id": "P02", "kind": "code", "ok": False},
                ],
            }
            ref_p = d / "ref.json"
            cand_p = d / "cand.json"
            out_p = d / "out.json"
            ref_p.write_text(json.dumps(base), encoding="utf-8")
            cand_p.write_text(json.dumps(cand), encoding="utf-8")
            eg.cmd_hard20_mcnemar(argparse.Namespace(ref=str(ref_p), cand=str(cand_p), out=str(out_p)))
            out = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(out["n_10_degraded"], 1)
            self.assertEqual(out["n_01_improved"], 1)
            self.assertEqual(out["exact_p"], 1.0)

            bad_len = json.loads(json.dumps(cand))
            bad_len["math_details"] = bad_len["math_details"][:1]
            cand_p.write_text(json.dumps(bad_len), encoding="utf-8")
            with self.assertRaises(ValueError):
                eg.cmd_hard20_mcnemar(argparse.Namespace(ref=str(ref_p), cand=str(cand_p), out=str(out_p)))

            bad_id = json.loads(json.dumps(cand))
            bad_id["hard20_details"][0]["id"] = "P02"
            bad_id["hard20_details"][1]["id"] = "P01"
            cand_p.write_text(json.dumps(bad_id), encoding="utf-8")
            with self.assertRaises(ValueError):
                eg.cmd_hard20_mcnemar(argparse.Namespace(ref=str(ref_p), cand=str(cand_p), out=str(out_p)))

            bad_kind = json.loads(json.dumps(cand))
            bad_kind["hard20_details"][0]["kind"] = "code"
            cand_p.write_text(json.dumps(bad_kind), encoding="utf-8")
            with self.assertRaises(ValueError):
                eg.cmd_hard20_mcnemar(argparse.Namespace(ref=str(ref_p), cand=str(cand_p), out=str(out_p)))


if __name__ == "__main__":
    unittest.main()
