#!/usr/bin/env python3
"""Sensitivity profiling, <=24 GiB EXL3 conversion (mcg + shared_gu_in),
and offline KL/PPL evaluation for Qwen4-35B-A3B on Blackwell."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_qwen4_common import (  # noqa: E402
    build_config_payload,
    copy_non_expert_assets,
    default_plan_v1,
    default_plan_v2,
    export_non_expert_shards,
    patch_exllamav3_qwen4,
    verify_exl3_checkpoint,
)
from quant_qwen4_eval import (  # noqa: E402
    capture_router_and_qsa,
    compare_router_and_qsa,
    eval_exllamav3_metrics,
    measure_gdn_state_error_512_32k,
    measure_hardware_noise_floor,
    selfquant_composite_loss,
)


def _compute_shared_rms(gu_weights: list[tuple[Any, Any]],
                        dev: Any, hidden: int = 2048) -> Any:
    import torch

    row_sq = torch.zeros((hidden,), dtype=torch.float64, device=dev)
    with torch.no_grad():
        for gw_cpu, uw_cpu in gu_weights:
            for W_cpu in (gw_cpu, uw_cpu):
                W = W_cpu.to(dev, dtype=torch.float32)
                osc = W.square().mean(dim=0, keepdim=True).sqrt()
                m = osc.mean().item()
                if m > 1e-30:
                    osc = osc / m
                    osc[osc.abs() < 1e-30] = 0.1
                    W_os = W / osc
                else:
                    W_os = W
                row_sq += W_os.square().mean(dim=1, dtype=torch.float64)
                del W, W_os
    shared_rms = (row_sq / float(2 * len(gu_weights))).sqrt().float().view(hidden, 1).contiguous()
    shared_rms[shared_rms.abs() < 1e-30] = 0.1
    return shared_rms


def _quantize_layer_experts(
    layer_idx: int,
    mlp: Any,
    capture_H: dict[str, Any],
    g_bits: int,
    d_bits: int,
    dev: torch.device,
    expert_subset: list[int] | None = None,
) -> tuple[list[tuple[float, dict[str, torch.Tensor]]], list[tuple[float, dict[str, torch.Tensor]]], list[int]]:
    import torch
    from exllamav3.modules.quant.exl3_lib.quantize import finalize_capture_H, quantize_exl3_batch

    e_ids = expert_subset if expert_subset is not None else list(range(len(mlp.gates)))
    g_shared = {2: 0.98, 3: 0.94, 4: 1.00}[g_bits]

    gu_weights: list[tuple[torch.Tensor, torch.Tensor]] = []
    down_weights: list[torch.Tensor] = []
    with torch.no_grad():
        for e in e_ids:
            gw = mlp.gates[e].inner.dequant_weight(dev).half().cpu().contiguous()
            uw = mlp.ups[e].inner.dequant_weight(dev).half().cpu().contiguous()
            dw = mlp.downs[e].inner.dequant_weight(dev).half().cpu().contiguous()
            gu_weights.append((gw, uw))
            down_weights.append(dw)

    shared_rms = _compute_shared_rms(gu_weights, dev)
    gu_h = capture_H["block.mlp.input"]
    h_seed = layer_idx * 10000 + 1
    gen_h = torch.Generator(device=dev).manual_seed(h_seed)
    q_fb, H_fin, L_fin, su_fin, H_diag_fin = finalize_capture_H(
        gu_h, {"K": g_bits, "devices": [dev], "seed": h_seed}, False, gen_h
    )
    assert not q_fb, f"Layer {layer_idx}: H_all_gu fell back!"
    H_fin_d = H_fin.to(dev)
    L_fin_d = L_fin.to(dev)
    su_fin_d = su_fin.to(dev)
    H_diag_d = H_diag_fin.to(dev) if H_diag_fin is not None else None
    H_data_gu = {
        "H": H_fin_d, "L": L_fin_d, "su": su_fin_d, "diag": H_diag_d,
        "count": gu_h["count"], "finalized": True, "q_fallback": False, "device": dev,
        "dev_cache": {("L", dev.index): L_fin_d, ("H", dev.index): H_fin_d},
    }
    shared_in = {"scale": shared_rms, "g": g_shared}

    weights_b, hdatas_b, qas_b = [], [], []
    for idx_e, e in enumerate(e_ids):
        gw_c, uw_c = gu_weights[idx_e]
        sb = layer_idx * 10000 + e * 10
        weights_b.extend([gw_c, uw_c])
        hdatas_b.extend([H_data_gu, H_data_gu])
        qas_b.extend([
            {
                "seed": sb + 1, "K": g_bits, "devices": [dev], "device_ratios": None,
                "apply_out_scales": True, "mcg": True, "fast_g_scale": True,
                "no_refit": True, "post_ldlq_sv": True, "shared_in": shared_in,
                "key": f"L{layer_idx}.e{e}.gate",
            },
            {
                "seed": sb + 2, "K": g_bits, "devices": [dev], "device_ratios": None,
                "apply_out_scales": True, "mcg": True, "fast_g_scale": True,
                "no_refit": True, "post_ldlq_sv": True, "shared_in": shared_in,
                "key": f"L{layer_idx}.e{e}.up",
            },
        ])
    res_gu = quantize_exl3_batch(weights_b, hdatas_b, qas_b, progress_str=None, verbose=False)
    del weights_b, hdatas_b, qas_b, gu_weights, H_data_gu, H_fin_d, L_fin_d, su_fin_d, H_diag_d, shared_rms

    # Down projections: use captured per-expert H (with safe meta fallback handled by finalize_capture_H)
    weights_d, hdatas_d, qas_d = [], [], []
    for idx_e, e in enumerate(e_ids):
        sb = layer_idx * 10000 + e * 10
        hd = capture_H.get(f"block.mlp.{e}.down")
        if hd is None or hd.get("count", 0) < 16:
            hd = {
                "H": torch.empty((512, 512), device="meta"),
                "count": 0, "finalized": False, "device": dev,
            }
        weights_d.append(down_weights[idx_e])
        hdatas_d.append(hd)
        qas_d.append({
            "seed": sb + 3, "K": d_bits, "devices": [dev], "device_ratios": None,
            "apply_out_scales": True, "mcg": True, "fast_g_scale": True,
            "no_refit": True, "post_ldlq_sv": True, "key": f"L{layer_idx}.e{e}.down",
        })
    res_d = quantize_exl3_batch(weights_d, hdatas_d, qas_d, progress_str=None, verbose=False)
    del weights_d, hdatas_d, qas_d, down_weights
    return res_gu, res_d, e_ids


def _swap_layer_exl3(cfg: Any, mlp: Any, res_gu: list, res_d: list,
                     e_ids: list[int], dev: torch.device) -> list[tuple[Any, Any, Any]]:
    import torch
    from exllamav3.modules.quant.exl3 import LinearEXL3

    saved, ref_suh = [], res_gu[0][1]["suh"]
    for idx_e, e in enumerate(e_ids):
        _, tg = res_gu[2 * idx_e]
        _, tu = res_gu[2 * idx_e + 1]
        _, td = res_d[idx_e]
        assert torch.equal(tg["suh"], ref_suh) and torch.equal(tu["suh"], ref_suh)
        saved.append((mlp.gates[e].inner, mlp.ups[e].inner, mlp.downs[e].inner))
        specs = [(mlp.gates[e], tg, 2048, 512, mlp.interm_dtype), (mlp.ups[e], tu, 2048, 512, mlp.interm_dtype), (mlp.downs[e], td, 512, 2048, torch.float)]
        for lin, td_e, inf, outf, dt in specs:
            lin.inner = LinearEXL3(cfg, inf, outf, suh=td_e["suh"].to(dev), svh=td_e["svh"].to(dev), trellis=td_e["trellis"].to(dev), mcg=td_e["mcg"].to(dev), out_dtype=dt, key=lin.key)
    return saved


def _restore_layer(mlp: Any, saved: list[tuple[Any, Any, Any]], e_ids: list[int]) -> None:
    for idx_e, e in enumerate(e_ids):
        g0, u0, d0 = saved[idx_e]
        mlp.gates[e].inner = g0
        mlp.ups[e].inner = u0
        mlp.downs[e].inner = d0


def run_sensitivity(args: argparse.Namespace) -> None:
    import torch
    from safetensors import safe_open
    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    from transformers import AutoTokenizer

    patch_exllamav3_qwen4(args.model)
    dev = torch.device("cuda:0")
    cfg = Qwen4ExpConfig(args.model)
    cfg.infer_params.packed_fp16_source = True
    cfg.infer_params.ngram_stream_from_disk = True
    model = Qwen4ExpModel.from_config(cfg)
    model.load(device=dev)
    tok = AutoTokenizer.from_pretrained(f"{args.model}/tokenizer-compat")

    with safe_open(args.cal_data, framework="pt", device="cpu") as f:
        cal_ids = f.get_tensor("cal_ids")[: args.cal_rows]
        heldout_ids = f.get_tensor("heldout_ids")

    m_ora, ora_eval, ora_held = eval_exllamav3_metrics(model, tok, heldout_ids, None, None, dev)
    noise = measure_hardware_noise_floor(model, tok, heldout_ids, ora_eval, ora_held, dev)
    kld_noise = float(noise["kld_noise_eval"])
    print(f"[Sensitivity] Oracle PPL={m_ora['eval_ppl']:.5f} held_ppl={m_ora['held_ppl']:.5f} | noise={noise}", flush=True)

    # Propagate FP16 states once across modules and record per-layer proxy error (32 sampled experts/L)
    # plus full-256E end-to-end KL on boundary, QSA, and interior GDN checkpoints
    e2e_layers = {0, 1, 3, 10, 19, 28, 35, 39}
    sample_experts = list(range(0, 256, 16))  # 16 experts/layer -> fast 40-layer proxy profile
    combos = [(2, 2), (2, 3), (3, 3), (3, 4)]

    states = [cal_ids[r : r + 1] for r in range(cal_ids.shape[0])]
    fwd_mods = model.fwd_modules
    layer_results: list[dict[str, Any]] = []

    for m_idx, (mod, inst, orig_idx) in enumerate(fwd_mods):
        if mod.key.endswith("lm_head") or mod.key.endswith("hyper_connection_mixer"):
            continue
        is_block = hasattr(mod, "mlp") and hasattr(mod.mlp, "gates")
        if is_block:
            L = mod.layer_idx
            ltype = cfg.layer_types[L]
            cap_H: dict[str, Any] = {}
            cap_sens: dict[str, Any] = {}
            with torch.no_grad():
                for r in range(len(states)):
                    inp = cal_ids[r : r + 1]
                    p = {"attn_mode": "flash_attn_nc"}
                    model.prepare_inputs(inp, p)
                    p.update({
                        "layer_instance": inst, "capture": cap_H, "capture_sens": cap_sens,
                        "activate_all_experts": True, "capture_only": True, "input_ids": inp,
                    })
                    rs = mod.prepare_for_device(states[r].to(dev), p)
                    mod.forward(rs, p)
                    del rs

            rec: dict[str, Any] = {"layer": L, "type": ltype, "proxy_32e": {}, "e2e_256e": {}}
            for gb, db in combos:
                res_gu, res_d, _ = _quantize_layer_experts(
                    L, mod.mlp, cap_H, gb, db, dev, expert_subset=sample_experts
                )
                g_err = sum(r[0] for r in res_gu[0::2]) / len(sample_experts)
                u_err = sum(r[0] for r in res_gu[1::2]) / len(sample_experts)
                d_err = sum(r[0] for r in res_d) / len(sample_experts)
                rec["proxy_32e"][f"g{gb}u{gb}d{db}"] = {
                    "gate_err": round(g_err, 6), "up_err": round(u_err, 6),
                    "down_err": round(d_err, 6), "total_err": round(g_err + u_err + d_err, 6),
                }
                del res_gu, res_d

            if L in e2e_layers:
                for gb, db in [(2, 2), (2, 3), (3, 3)]:
                    res_gu, res_d, e_ids = _quantize_layer_experts(L, mod.mlp, cap_H, gb, db, dev)
                    saved = _swap_layer_exl3(cfg, mod.mlp, res_gu, res_d, e_ids, dev)
                    m_q, _, _ = eval_exllamav3_metrics(model, tok, heldout_ids, ora_eval, ora_held, dev, kld_noise=kld_noise)
                    rec["e2e_256e"][f"g{gb}u{gb}d{db}"] = m_q
                    _restore_layer(mod.mlp, saved, e_ids)
                    del res_gu, res_d, saved
                    torch.cuda.empty_cache()

            layer_results.append(rec)
            p22 = rec["proxy_32e"]["g2u2d2"]["total_err"]
            p23 = rec["proxy_32e"]["g2u2d3"]["total_err"]
            p33 = rec["proxy_32e"]["g3u3d3"]["total_err"]
            print(f"  L{L:02d} ({ltype[:3]}): proxy g2u2d2={p22:.4f} g2u2d3={p23:.4f} g3u3d3={p33:.4f}", flush=True)
            del cap_H, cap_sens

        # Advance states unquantized for clean per-layer sensitivity isolation
        with torch.no_grad():
            for r in range(len(states)):
                inp = cal_ids[r : r + 1]
                p = {"attn_mode": "flash_attn_nc", "layer_instance": inst, "resid_defer": False}
                x_prep = model.prepare_inputs(inp, p)
                x_in = x_prep if m_idx == 0 else states[r]
                x_out = mod.prepare_for_device(x_in, p)
                x_out = mod.forward(x_out, p)
                states[r] = x_out.cpu()
        gc.collect()
        torch.cuda.empty_cache()

    out = {"oracle": m_ora, "noise_floor": noise, "cal_rows": args.cal_rows, "layers": layer_results}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[Sensitivity] Saved {args.out}", flush=True)


def run_convert(args: argparse.Namespace) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel

    src_dir = Path(args.model)
    out_dir = Path(args.out)
    plan_obj = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    layer_bits = plan_obj["layer_bits"] if "layer_bits" in plan_obj else plan_obj
    name = plan_obj.get("name", out_dir.name)

    if args.start_layer == 0:
        copy_non_expert_assets(src_dir, out_dir, layer_bits, name)
    stats_dir = out_dir / "_stats"
    stats_dir.mkdir(exist_ok=True)

    patch_exllamav3_qwen4(args.model)
    dev = torch.device("cuda:0")
    cfg = Qwen4ExpConfig(args.model)
    cfg.infer_params.packed_fp16_source = True
    cfg.infer_params.ngram_stream_from_disk = True
    model = Qwen4ExpModel.from_config(cfg)
    model.load(device=dev)

    with safe_open(args.cal_data, framework="pt", device="cpu") as f:
        cal_ids = f.get_tensor("cal_ids")[: args.cal_rows]

    fwd_mods = model.fwd_modules
    if args.start_layer == 0:
        states = [cal_ids[r : r + 1] for r in range(cal_ids.shape[0])]
        out_wm = export_non_expert_shards(src_dir, out_dir, args.include_mtp)
        (stats_dir / "non_expert_wm.json").write_text(json.dumps(out_wm) + "\n", encoding="utf-8")
    else:
        states = torch.load(stats_dir / f"states_L{args.start_layer:02d}.pt", weights_only=True)

    t_all0 = time.time()
    active = args.start_layer == 0
    for m_idx, (mod, inst, _) in enumerate(fwd_mods):
        if mod.key.endswith("lm_head") or mod.key.endswith("hyper_connection_mixer"):
            continue
        if not active:
            if mod.key == f"model.language_model.layers.{args.start_layer}":
                active = True
            else:
                continue
        is_block = hasattr(mod, "mlp") and hasattr(mod.mlp, "gates")
        if is_block:
            L = mod.layer_idx
            if L > args.end_layer:
                break
            lb = layer_bits[str(L)]
            gb, ub, db = int(lb["gate"]), int(lb["up"]), int(lb["down"])
            assert gb == ub and db >= gb
            t_l0 = time.time()
            cap_H: dict[str, Any] = {}
            with torch.no_grad():
                for r in range(len(states)):
                    inp = cal_ids[r : r + 1]
                    p = {"attn_mode": "flash_attn_nc"}
                    model.prepare_inputs(inp, p)
                    p.update({
                        "layer_instance": inst, "capture": cap_H,
                        "activate_all_experts": True, "capture_only": True, "input_ids": inp,
                    })
                    rs = mod.prepare_for_device(states[r].to(dev), p)
                    mod.forward(rs, p)
                    del rs
            t_cal = time.time() - t_l0

            t_q0 = time.time()
            res_gu, res_d, e_ids = _quantize_layer_experts(L, mod.mlp, cap_H, gb, db, dev)
            t_q = time.time() - t_q0

            # Save layer shard atomically & assert shared_gu_in
            shard_name = f"model-experts-{L:02d}.safetensors"
            exp_tensors: dict[str, torch.Tensor] = {}
            ref_suh = res_gu[0][1]["suh"]
            for idx_e, e in enumerate(e_ids):
                for proj_name, tdict in (
                    ("gate_proj", res_gu[2 * idx_e][1]),
                    ("up_proj", res_gu[2 * idx_e + 1][1]),
                    ("down_proj", res_d[idx_e][1]),
                ):
                    if proj_name in ("gate_proj", "up_proj"):
                        assert torch.equal(tdict["suh"], ref_suh)
                    base = f"model.language_model.layers.{L}.mlp.experts.{e}.{proj_name}"
                    for tk, tv in tdict.items():
                        full_k = f"{base}.{tk}"
                        exp_tensors[full_k] = tv.cpu().contiguous()

            tmp_p = out_dir / f"{shard_name}.tmp"
            final_p = out_dir / shard_name
            save_file(exp_tensors, str(tmp_p))
            os.replace(tmp_p, final_p)
            del exp_tensors, cap_H

            # Swap in quantized EXL3 layer for sequential error-compensated propagation
            _swap_layer_exl3(cfg, mod.mlp, res_gu, res_d, e_ids, dev)
            del res_gu, res_d
            torch.cuda.empty_cache()

            l_stat = {
                "layer": L, "bits": lb, "bytes": final_p.stat().st_size,
                "cal_s": round(t_cal, 2), "quant_s": round(t_q, 2),
            }
            (stats_dir / f"L{L:02d}.json").write_text(json.dumps(l_stat, indent=2) + "\n", encoding="utf-8")
            print(
                f"  [L{L:02d}/39] g=u={gb} d={db} | cal={t_cal:.1f}s quant={t_q:.1f}s "
                f"| size={final_p.stat().st_size/1024**2:.1f} MiB | elapsed={(time.time()-t_all0)/60:.1f}m",
                flush=True,
            )

        if m_idx < len(fwd_mods) - 3:
            with torch.no_grad():
                for r in range(len(states)):
                    inp = cal_ids[r : r + 1]
                    p = {"attn_mode": "flash_attn_nc", "layer_instance": inst, "resid_defer": False}
                    x_prep = model.prepare_inputs(inp, p)
                    x_in = x_prep if m_idx == 0 else states[r]
                    x_out = mod.prepare_for_device(x_in, p)
                    states[r] = mod.forward(x_out, p).cpu()
        if is_block:
            mod.unload()
        gc.collect()
        torch.cuda.empty_cache()
        if is_block and mod.layer_idx >= args.end_layer:
            break

    if args.end_layer < 39:
        torch.save(states, stats_dir / f"states_L{args.end_layer + 1:02d}.pt")
        print(f"[Convert] Chunk L{args.start_layer}..L{args.end_layer} saved in {(time.time()-t_all0)/60:.1f} min", flush=True)
        return

    out_wm = json.loads((stats_dir / "non_expert_wm.json").read_text(encoding="utf-8"))
    for li in range(40):
        sn = f"model-experts-{li:02d}.safetensors"
        with safe_open(str(out_dir / sn), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                out_wm[k] = sn
    for sp in stats_dir.glob("states_L*.pt"):
        sp.unlink()
    total_size = sum((out_dir / sf).stat().st_size for sf in set(out_wm.values()))
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": out_wm}, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    ver = verify_exl3_checkpoint(out_dir)
    print(f"[Convert] COMPLETE & VERIFIED in {(time.time()-t_all0)/60:.1f} min -> {json.dumps(ver, indent=2)}", flush=True)


def run_eval(args: argparse.Namespace) -> None:
    import torch
    from safetensors import safe_open
    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    import torch
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from transformers import AutoTokenizer

    patch_exllamav3_qwen4(args.model)
    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(f"{args.model}/tokenizer-compat")
    with safe_open(args.cal_data, framework="pt", device="cpu") as f:
        heldout_ids = f.get_tensor("heldout_ids")

    # 1. Oracle logits from FP8 reference
    cfg_ora = Qwen4ExpConfig(args.model)
    cfg_ora.infer_params.packed_fp16_source = True
    cfg_ora.infer_params.ngram_stream_from_disk = True
    m_ora_model = Qwen4ExpModel.from_config(cfg_ora)
    m_ora_model.load(device=dev)
    ora_stats, ora_eval, ora_held = eval_exllamav3_metrics(m_ora_model, tok, heldout_ids, None, None, dev)
    noise = measure_hardware_noise_floor(m_ora_model, tok, heldout_ids, ora_eval, ora_held, dev)
    ref_router_qsa = capture_router_and_qsa(m_ora_model, heldout_ids)
    gdn_state_512_32k = measure_gdn_state_error_512_32k(m_ora_model, heldout_ids, dev)
    kld_noise = float(noise["kld_noise_eval"])
    print(f"[Eval] FP8 Oracle: {ora_stats['eval_ppl']} | noise={noise} | gdn_512_32k={gdn_state_512_32k}", flush=True)
    m_ora_model.unload()
    del m_ora_model
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load converted EXL3 checkpoint (dense BF16 + PLE f8_e4m3 + experts EXL3 mcg)
    ckpt = Path(args.ckpt)
    cfg_q = Qwen4ExpConfig(str(ckpt))
    cfg_q.infer_params.ngram_stream_from_disk = True
    q_model = Qwen4ExpModel.from_config(cfg_q)
    # Use load(device=dev) for dense/PLE + swap LinearEXL3 from model-experts-XX.safetensors
    q_model.load(device=dev)
    for mod in q_model.modules:
        if hasattr(mod, "mlp") and hasattr(mod.mlp, "gates"):
            L = mod.layer_idx
            with safe_open(str(ckpt / f"model-experts-{L:02d}.safetensors"), framework="pt", device="cpu") as sf:
                for e in range(256):
                    for proj_name, lin in (
                        ("gate_proj", mod.mlp.gates[e]),
                        ("up_proj", mod.mlp.ups[e]),
                        ("down_proj", mod.mlp.downs[e]),
                    ):
                        b = f"model.language_model.layers.{L}.mlp.experts.{e}.{proj_name}"
                        if isinstance(lin.inner, LinearEXL3):
                            continue
                        lin.inner = LinearEXL3(
                            cfg_q, lin.in_features, lin.out_features,
                            suh=sf.get_tensor(f"{b}.suh").to(dev),
                            svh=sf.get_tensor(f"{b}.svh").to(dev),
                            trellis=sf.get_tensor(f"{b}.trellis").to(dev),
                            mcg=sf.get_tensor(f"{b}.mcg").to(dev),
                            out_dtype=lin.out_dtype, key=lin.key,
                        )
    q_stats, _, _ = eval_exllamav3_metrics(q_model, tok, heldout_ids, ora_eval, ora_held, dev, kld_noise=kld_noise)
    q_router_qsa = compare_router_and_qsa(ref_router_qsa, capture_router_and_qsa(q_model, heldout_ids), dev)
    q_stats["router_and_qsa_drift"] = q_router_qsa
    q_stats["selfquant_composite_L"] = selfquant_composite_loss(
        q_stats["eval_kl"], kld_noise, q_stats["flipped_worse"],
        q_stats["mcnemar_eval"]["total_tokens"], q_router_qsa["mean_top8_jaccard"],
    )
    print(
        f"[Eval] EXL3 Base ({ckpt.name}, BF16 dense): PPL={q_stats['eval_ppl']} KL={q_stats['eval_kl']} "
        f"KLD_net={q_stats['kld_net']} SameTop={q_stats['same_top_token_pct']}% "
        f"flips(-/+)={q_stats['flipped_worse']}/{q_stats['flipped_better']} "
        f"J_r={q_router_qsa['mean_top8_jaccard']} L={q_stats['selfquant_composite_L']}",
        flush=True,
    )

    # 3. EXP-054 Dense-FP8 + lm_head FP8 overlay check on converted EXL3 model
    from quant_qwen4_ufr import _fp8_rt
    dense_prot = ("mlp.gate", "shared_expert_gate", "indexer", "in_proj_a", "in_proj_b", "conv1d", "norm", "embed_tokens", "ple", "experts")
    for mod in q_model.modules:
        for sub in mod:
            if hasattr(sub, "inner") and hasattr(sub, "key") and sub.inner is not None:
                lk = sub.key.lower()
                if any(pk in lk for pk in dense_prot):
                    continue
                if hasattr(sub.inner, "weight") and sub.inner.weight.numel() >= 65536:
                    w = sub.inner.weight
                    w.data.copy_(_fp8_rt(w.data))
    fp8_stats, _, _ = eval_exllamav3_metrics(q_model, tok, heldout_ids, ora_eval, ora_held, dev, kld_noise=kld_noise)
    fp8_router_qsa = compare_router_and_qsa(ref_router_qsa, capture_router_and_qsa(q_model, heldout_ids), dev)
    fp8_stats["router_and_qsa_drift"] = fp8_router_qsa
    fp8_stats["selfquant_composite_L"] = selfquant_composite_loss(
        fp8_stats["eval_kl"], kld_noise, fp8_stats["flipped_worse"],
        fp8_stats["mcnemar_eval"]["total_tokens"], fp8_router_qsa["mean_top8_jaccard"],
    )
    print(
        f"[Eval] EXL3 + EXP-054 Dense-FP8 + lm_head=FP8: PPL={fp8_stats['eval_ppl']} KL={fp8_stats['eval_kl']} "
        f"KLD_net={fp8_stats['kld_net']} SameTop={fp8_stats['same_top_token_pct']}% "
        f"flips(-/+)={fp8_stats['flipped_worse']}/{fp8_stats['flipped_better']} "
        f"J_r={fp8_router_qsa['mean_top8_jaccard']} L={fp8_stats['selfquant_composite_L']}",
        flush=True,
    )

    out = {
        "oracle": ora_stats,
        "noise_floor": noise,
        "gdn_state_512_32k": gdn_state_512_32k,
        "exl3_base": q_stats,
        "exl3_exp054_dense_fp8": fp8_stats,
        "ckpt": ckpt.name,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["census", "sensitivity", "convert", "eval", "verify"])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--plan", default="")
    ap.add_argument("--cal-data", default="cal_and_heldout.safetensors")
    ap.add_argument("--cal-rows", type=int, default=64)
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--end-layer", type=int, default=39)
    ap.add_argument("--include-mtp", action="store_true")
    args = ap.parse_args()

    if args.mode == "census":
        cfg_dir = Path(args.out) if args.out else Path("configs")
        cfg_dir.mkdir(parents=True, exist_ok=True)
        mpath = Path(args.model)
        if mpath.is_dir():
            src_cfg = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
        elif mpath.is_file():
            src_cfg = json.loads(mpath.read_text(encoding="utf-8"))
        else:
            src_cfg = None
        p1 = build_config_payload("Qwen4-35B-A3B-EXL3-3090-v1", default_plan_v1(), src_cfg)
        p2 = build_config_payload("Qwen4-35B-A3B-EXL3-3090-v2", default_plan_v2(), src_cfg)
        (cfg_dir / "quant_exl3_3090_v1.json").write_text(json.dumps(p1, indent=2) + "\n", encoding="utf-8", newline="\n")
        (cfg_dir / "quant_exl3_3090_v2.json").write_text(json.dumps(p2, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"v1": p1["vram_budgets_gib"], "v2": p2["vram_budgets_gib"]}, indent=2))
        return 0
    if args.mode == "sensitivity":
        run_sensitivity(args)
        return 0
    if args.mode == "convert":
        run_convert(args)
        return 0
    if args.mode == "eval":
        run_eval(args)
        return 0
    if args.mode == "verify":
        res = verify_exl3_checkpoint(args.ckpt or args.out)
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
