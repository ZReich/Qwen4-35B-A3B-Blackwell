#!/usr/bin/env python3
"""Unit tests for scripts/roofline.py (qwen4_moe accuracy + legacy backward compatibility)."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import roofline  # noqa: E402

QWEN4_CFG_PATH = ROOT / "configs" / "qwen4_35b_a3b_fp8_config.json"


class TestRoofline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qwen4_cfg = json.loads(QWEN4_CFG_PATH.read_text(encoding="utf-8"))
        cls.qwen3_cfg = {
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 151936,
            "moe_intermediate_size": 768,
            "num_experts": 128,
            "num_experts_per_tok": 8,
        }

    def test_qwen4_exact_active_params(self) -> None:
        res = roofline.analyze(
            self.qwen4_cfg,
            "sm120-300w",
            moe_bpp=8.002,
            attn_bpp=16.0,
            head_bpp=16.0,
            accept_per_round=1.0,
            dense_bpp=16.0,
            emit_json=True,
        )
        self.assertEqual(res["architecture_mode"], "qwen4_moe")
        self.assertEqual(res["l_gdn"], 30)
        self.assertEqual(res["l_qsa"], 10)
        self.assertEqual(res["active_params_body"], 2_814_866_560)
        self.assertEqual(res["compute_active_params"], 3_323_425_920)

    def test_qwen4_active_bytes_and_bw_ceilings(self) -> None:
        # Official FP8 MoE + BF16 dense/head: 5.640 GB/tok -> 270.0 tok/s (sm120-300w)
        off = roofline.analyze(
            self.qwen4_cfg,
            "sm120-300w",
            moe_bpp=8.002,
            attn_bpp=16.0,
            head_bpp=16.0,
            accept_per_round=1.0,
            dense_bpp=16.0,
            emit_json=True,
        )
        self.assertEqual(round(off["active_bytes_total"]), 5_640_470_538)
        self.assertAlmostEqual(off["active_bytes_total"] / 1e9, 5.640, places=3)
        self.assertAlmostEqual(off["decode_eff_tok_s"], 270.0, places=1)

        # EXP-054 Arm A: 3.896 GB/tok -> 390.9 tok/s (sm120-300w)
        arm_a = roofline.analyze(
            self.qwen4_cfg,
            "sm120-300w",
            moe_bpp=8.002,
            attn_bpp=8.0,
            head_bpp=16.0,
            accept_per_round=1.0,
            dense_bpp=8.0,
            emit_json=True,
        )
        self.assertAlmostEqual(arm_a["active_bytes_total"] / 1e9, 3.896, places=3)
        self.assertAlmostEqual(arm_a["decode_eff_tok_s"], 390.9, places=1)

        # EXP-054 Arm B: 3.387 GB/tok at 8.0 bpp (3.388 GB/tok at 8.002 block-FP8 bpp)
        arm_b_8 = roofline.analyze(
            self.qwen4_cfg,
            "sm120-300w",
            moe_bpp=8.002,
            attn_bpp=8.0,
            head_bpp=8.0,
            accept_per_round=1.0,
            dense_bpp=8.0,
            emit_json=True,
        )
        self.assertAlmostEqual(arm_b_8["active_bytes_total"] / 1e9, 3.387, places=3)
        self.assertAlmostEqual(arm_b_8["decode_eff_tok_s"], 449.6, places=0)

        arm_b_blk = roofline.analyze(
            self.qwen4_cfg,
            "sm120-300w",
            moe_bpp=8.002,
            attn_bpp=8.002,
            head_bpp=8.0,
            accept_per_round=1.0,
            dense_bpp=8.002,
            emit_json=True,
        )
        self.assertAlmostEqual(arm_b_blk["active_bytes_total"] / 1e9, 3.388, places=3)

    def test_qwen4_prefill_flops_and_state(self) -> None:
        res_120 = roofline.analyze(
            self.qwen4_cfg,
            "sm120-300w",
            moe_bpp=8.002,
            attn_bpp=16.0,
            head_bpp=16.0,
            accept_per_round=1.0,
            dense_bpp=16.0,
            kv_bpp=16.0,
            gdn_state_bpp=32.0,
            ctx=131072,
            emit_json=True,
        )
        # 2*3,323,425,920 + 4*30*32*128*128 + 2*10*2048*16*256 + 10*(16384/4)*4*128
        expected_16k_flops = (
            2.0 * 3_323_425_920
            + 4.0 * 30 * 32 * 128 * 128
            + 2.0 * 10 * 2048 * 16 * 256
            + 10 * (16384 / 4) * 4 * 128
        )
        self.assertAlmostEqual(res_120["prefill_flops_per_tok_16k"], expected_16k_flops, places=1)
        self.assertGreater(res_120["prefill_16k_tok_s"], 52000.0)
        self.assertGreater(res_120["prefill_128k_tok_s"], 50500.0)
        self.assertAlmostEqual(res_120["active_bytes_total"] / 1e9, 5.850, places=3)

    def test_backward_compat_non_qwen4(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = roofline.analyze(
                self.qwen3_cfg,
                "sm120-300w",
                moe_bpp=4.8,
                attn_bpp=8.1,
                head_bpp=12.0,
                accept_per_round=3.2,
            )
        out = buf.getvalue()
        self.assertEqual(res["architecture_mode"], "standard")
        self.assertIn("Active body params/tok: 2.72 B | Active weight read/tok: 2.59 GB", out)
        self.assertIn("Decode BW Roofline (undrafted 1-stream):   587.7 tok/s (85% BW) |  691.5 tok/s (100% peak)", out)
        self.assertIn("Prefill Compute Roofline (360 TFLOPS):  16k ~28,799 tok/s | 128k ~6,250 tok/s", out)

    def test_qwen4_null_and_zero_optional_fields(self) -> None:
        base_tc = {
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "moe_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "full_attention_interval": None,
            "indexer_compress_ratio": None,
            "shared_expert_intermediate_size": None,
            "ple_layer_ids": None,
            "indexer_budget": None,
        }
        cfg_null = {"model_type": "qwen4_moe", "text_config": dict(base_tc)}
        res_null = roofline.analyze(
            cfg_null,
            "sm120-300w",
            moe_bpp=8.002,
            attn_bpp=16.0,
            head_bpp=16.0,
            accept_per_round=1.0,
            dense_bpp=16.0,
            kv_bpp=2.25,
            gdn_state_bpp=8.0,
            ctx=16384,
            emit_json=True,
        )
        self.assertEqual(res_null["architecture_mode"], "qwen4_moe")
        self.assertEqual(res_null["l_qsa"], 10)
        self.assertEqual(res_null["l_gdn"], 30)
        self.assertEqual(res_null["shared_expert_intermediate_size"], 0)
        self.assertEqual(res_null["indexer_budget"], 2048)
        self.assertGreater(res_null["decode_eff_tok_s"], 0.0)
        self.assertGreater(res_null["prefill_16k_tok_s"], 0.0)

        # Also test indexer_compress_ratio=0 and full_attention_interval=0 divisors
        cfg_zero = {
            "model_type": "qwen4_moe",
            "text_config": {
                **base_tc,
                "full_attention_interval": 0,
                "indexer_compress_ratio": 0,
            },
        }
        res_zero = roofline.analyze(
            cfg_zero,
            "sm121",
            moe_bpp=8.002,
            attn_bpp=8.0,
            head_bpp=8.0,
            accept_per_round=1.0,
            dense_bpp=8.0,
            kv_bpp=2.25,
            gdn_state_bpp=8.0,
            ctx=8192,
            emit_json=True,
        )
        self.assertEqual(res_zero["l_qsa"], 10)
        self.assertGreater(res_zero["decode_eff_tok_s"], 0.0)
        self.assertGreater(res_zero["prefill_128k_tok_s"], 0.0)

    def test_standard_null_optional_fields(self) -> None:
        cfg = {
            **self.qwen3_cfg,
            "local_layer_ids": None,
            "num_experts": None,
            "num_experts_per_tok": None,
            "n_shared_experts": None,
            "moe_intermediate_size": None,
            "intermediate_size": 768,
        }
        res = roofline.analyze(
            cfg,
            "sm120-300w",
            moe_bpp=4.8,
            attn_bpp=8.1,
            head_bpp=12.0,
            accept_per_round=3.2,
            emit_json=True,
        )
        self.assertEqual(res["architecture_mode"], "standard")
        self.assertEqual(res["active_experts"], 1)
        self.assertGreater(res["decode_eff_tok_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
