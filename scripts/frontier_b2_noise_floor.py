#!/usr/bin/env python3
"""
Stage-2 Step 0: Measure Reference Hardware/Engine Noise Floor eta_0 on server1 (sm_120)
comparing B=1 vs B=8 and EXL3_GR_MIX_TILED=1 vs 0 across:
  - 40-chunk x 512-token multi-domain KLD slice
  - 120-item paired McNemar slice
  - 40-layer MoE Top-8 Router Jaccard
  - 10-layer QSA 512-block Indexer overlap
  - GDN state rel-RMS at 512 and 32k (FP32 vs BF16 vs INT8)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontier_b2_common import (  # noqa: E402
    build_disjoint_eval_and_cal,
    eval_anti_drift_suite,
    query_gpu_telemetry,
)
from quant_qwen4_common import patch_exllamav3_qwen4  # noqa: E402
from quant_qwen4_eval import measure_gdn_state_error_512_32k  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cal-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-idx", type=int, default=1)
    args = ap.parse_args()

    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    from transformers import AutoTokenizer

    t0 = time.time()
    patch_exllamav3_qwen4(args.model)
    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(f"{args.model}/tokenizer-compat")
    suite = build_disjoint_eval_and_cal(tok, args.cal_dir)

    cfg = Qwen4ExpConfig(args.model)
    cfg.infer_params.packed_fp16_source = True
    cfg.infer_params.ngram_stream_from_disk = True
    model = Qwen4ExpModel.from_config(cfg)
    model.load(device=dev)
    t_load = time.time() - t0
    print(f"[NoiseFloor] Model loaded in {t_load:.1f}s | {query_gpu_telemetry(args.gpu_idx)}", flush=True)

    # 1. Oracle baseline (B=8 on 40-chunk, EXL3_GR_MIX_TILED=1 default)
    t_ev = time.time()
    ora = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=True)
    t_eval_s = time.time() - t_ev
    print(f"[NoiseFloor] Oracle eval in {t_eval_s:.1f}s | PPL_40={ora['metrics']['ppl_40chunk']} PPL_120={ora['metrics']['ppl_120mc']}", flush=True)

    # 2. Noise measurement A: B=1 vs B=8 reference
    t_b1 = time.time()
    m_b1 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=0.0, batch_size_40=1, include_router_qsa=True)
    print(f"[NoiseFloor B=1 vs B=8] ({time.time()-t_b1:.1f}s) kld_40={m_b1['kld_40chunk']} stt_40={m_b1['stt_40chunk_pct']}% n10={m_b1['mcnemar_tok']['n_10']} n01={m_b1['mcnemar_tok']['n_01']}", flush=True)

    # 3. Noise measurement B: EXL3_GR_MIX_TILED=0 vs default (1) at B=8
    os.environ["EXL3_GR_MIX_TILED"] = "0"
    m_notiled = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=0.0, batch_size_40=8, include_router_qsa=True)
    os.environ.pop("EXL3_GR_MIX_TILED", None)
    print(f"[NoiseFloor GR_MIX_TILED=0 vs 1] kld_40={m_notiled['kld_40chunk']} stt_40={m_notiled['stt_40chunk_pct']}% thin_stt={m_notiled['thin_margin_stt_pct']}% n10={m_notiled['mcnemar_tok']['n_10']} n01={m_notiled['mcnemar_tok']['n_01']}", flush=True)

    # 4. GDN state 512 & 32k baseline
    gdn_err = measure_gdn_state_error_512_32k(model, suite["eval_40"], dev=dev)
    print(f"[NoiseFloor GDN 512/32k] {gdn_err}", flush=True)

    eta_0_b1_b8 = m_b1["kld_40chunk"]
    eta_0_kernel = m_notiled["kld_40chunk"]
    eta_0_recommended = max(eta_0_b1_b8, eta_0_kernel)

    telem = query_gpu_telemetry(args.gpu_idx)
    model.unload()

    out = {
        "schema": "frontier_b2_noise_floor_v1",
        "chip": "RTX PRO 6000 Blackwell Max-Q (sm_120)",
        "engine": "exllamav3 Qwen4ExpModel (packed_fp16_source)",
        "load_s": round(t_load, 1),
        "single_eval_s": round(t_eval_s, 1),
        "oracle_baseline": ora["metrics"],
        "noise_b1_vs_b8": m_b1,
        "noise_gr_mix_tiled0_vs_1": m_notiled,
        "gdn_state_baseline_512_32k": gdn_err,
        "eta_0_b1_vs_b8": eta_0_b1_b8,
        "eta_0_kernel_toggle": eta_0_kernel,
        "eta_0_selected": eta_0_recommended,
        "gpu_telemetry": telem,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[DONE NoiseFloor] eta_0_selected={eta_0_recommended} | power={telem.get('power_w')}W", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
