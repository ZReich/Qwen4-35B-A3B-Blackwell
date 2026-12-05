#!/usr/bin/env python3
"""Compute GPU Speed-of-Light Roofline ceilings (decode BW & prefill TFLOPS)
from a model's config.json for sm_120 (RTX PRO 6000) and sm_121 (DGX Spark GB10)."""

import argparse
import json
from pathlib import Path

GPUS = {
    "sm120-300w": {
        "name": "RTX PRO 6000 Blackwell Max-Q (300W)",
        "bw_peak_gbs": 1792.0,
        "bw_eff_gbs": 1523.0,      # ~85% sustained GDDR7 STREAM
        "tflops_mixed_eff": 360.0, # sustained 300W power-capped FP4/FP8/BF16 mix
        "vram_gib": 96.0,
    },
    "sm120-600w": {
        "name": "RTX PRO 6000 Blackwell Workstation (600W)",
        "bw_peak_gbs": 1792.0,
        "bw_eff_gbs": 1550.0,
        "tflops_mixed_eff": 620.0,
        "vram_gib": 96.0,
    },
    "sm121": {
        "name": "DGX Spark GB10 (sm_121)",
        "bw_peak_gbs": 273.0,
        "bw_eff_gbs": 235.0,
        "tflops_mixed_eff": 120.0,
        "vram_gib": 128.0,
    },
}


def _opt(d: dict, key: str, default):
    val = d.get(key)
    return default if val is None else val


def is_qwen4(cfg: dict, tc: dict) -> bool:
    if cfg.get("model_type") in ("qwen4_moe", "qwen4", "qwen4_text"):
        return True
    if tc.get("model_type") in ("qwen4_moe_text", "qwen4_text"):
        return True
    return "linear_num_key_heads" in tc and "hc_count" in tc


def _format_standard_report(res: dict) -> str:
    lines = [
        f"=== Roofline: {res['gpu_name']} ===",
        (
            f"Architecture: H={res['hidden_size']}, layers={res['num_hidden_layers']} "
            f"(effective visits={res['effective_visits']}), "
            f"active_experts={res['active_experts']}, inter={res['intermediate_size']}"
        ),
        (
            f"Active body params/tok: {res['active_params_body']/1e9:.2f} B | "
            f"Active weight read/tok: {res['active_bytes_total']/1e9:.2f} GB"
        ),
        f"  - Attention ({res['attn_bpp']:.1f} bpp): {res['active_bytes_attn']/1e9:.2f} GB",
        f"  - MoE ({res['moe_bpp']:.2f} bpp):       {res['active_bytes_moe']/1e9:.2f} GB",
        f"  - LM Head ({res['head_bpp']:.1f} bpp):   {res['active_bytes_head']/1e9:.2f} GB",
        (
            f"Decode BW Roofline (undrafted 1-stream):  "
            f"{res['decode_eff_tok_s']:6.1f} tok/s (85% BW) | "
            f"{res['decode_peak_tok_s']:6.1f} tok/s (100% peak)"
        ),
        (
            f"Decode BW Roofline (drafted ~{res['accept_per_round']:.1f} tok/rnd): "
            f"{res['decode_drafted_est_tok_s']:6.1f} tok/s (est practical 1x)"
        ),
        (
            f"Prefill Compute Roofline ({res['tflops_mixed_eff']:.0f} TFLOPS):  "
            f"16k ~{res['prefill_16k_tok_s']:,.0f} tok/s | "
            f"128k ~{res['prefill_128k_tok_s']:,.0f} tok/s"
        ),
    ]
    return "\n".join(lines)


def _format_qwen4_report(res: dict) -> str:
    b = res["breakdown_bytes"]
    p = res["breakdown_params"]
    lines = [
        f"=== Roofline: {res['gpu_name']} ===",
        (
            f"Architecture (qwen4_moe): H={res['hidden_size']}, "
            f"layers={res['num_hidden_layers']} ({res['l_gdn']}x GDN + {res['l_qsa']}x QSA), "
            f"routed_active={res['num_experts_per_tok']}/{res['num_experts']} + 1 shared, "
            f"inter={res['moe_intermediate_size']}, hc={res['hc_count']}x{res['hc_lowrank']}"
        ),
        (
            f"Active body params/tok: {res['active_params_body']/1e9:.3f} B | "
            f"Compute-active total (incl. lm_head): {res['compute_active_params']/1e9:.3f} B "
            f"({res['compute_active_params']:,})"
        ),
        f"Active weight+state read/tok: {res['active_bytes_total']/1e9:.3f} GB ({res['active_bytes_total']:,.0f} B)",
        f"  - QSA Attn ({res['attn_bpp']:.2f} bpp, {p['qsa_proj']/1e6:.1f}M):    {b['qsa_proj']/1e9:.3f} GB",
        f"  - Dense GDN/HC/Sh ({res['dense_bpp']:.2f} bpp, {p['dense_proj']/1e9:.3f}B): {b['dense_proj']/1e9:.3f} GB",
        f"  - Protected BF16 ({p['protected']/1e6:.1f}M):            {b['protected']/1e9:.3f} GB",
        f"  - Routed MoE ({res['moe_bpp']:.3f} bpp, {p['moe_routed']/1e9:.3f}B): {b['moe_routed']/1e9:.3f} GB",
        f"  - LM Head ({res['head_bpp']:.2f} bpp, {p['head']/1e6:.1f}M):      {b['head']/1e9:.3f} GB",
    ]
    if res["kv_bpp"] is not None:
        lines.append(
            f"  - KV+GDN State (ctx={res['ctx']}, kv={res['kv_bpp']:.2f} bpp, gdn={res['gdn_state_bpp']:.1f} bpp): "
            f"{b['state']/1e9:.3f} GB"
        )
    lines.extend([
        (
            f"Decode BW Roofline (undrafted 1-stream):  "
            f"{res['decode_eff_tok_s']:6.1f} tok/s (85% BW) | "
            f"{res['decode_peak_tok_s']:6.1f} tok/s (100% peak)"
        ),
        (
            f"Decode BW Roofline (drafted ~{res['accept_per_round']:.1f} tok/rnd): "
            f"{res['decode_drafted_est_tok_s']:6.1f} tok/s (est practical 1x)"
        ),
        (
            f"Prefill Compute Roofline ({res['tflops_mixed_eff']:.0f} TFLOPS):  "
            f"16k ~{res['prefill_16k_tok_s']:,.0f} tok/s | "
            f"128k ~{res['prefill_128k_tok_s']:,.0f} tok/s"
        ),
    ])
    return "\n".join(lines)


def analyze_standard(
    cfg: dict,
    gpu_key: str,
    moe_bpp: float,
    attn_bpp: float,
    head_bpp: float,
    accept_per_round: float,
    dense_bpp: float | None = None,
    kv_bpp: float | None = None,
    gdn_state_bpp: float | None = None,
    ctx: int = 131072,
) -> dict:
    del dense_bpp, gdn_state_bpp  # Not separately modeled on legacy standard configs
    tc = cfg.get("text_config") or cfg
    H = tc["hidden_size"]
    L = tc["num_hidden_layers"]
    loop = tc.get("loop_config") or {}
    if loop:
        core_len = _opt(loop, "core_end", 0) - _opt(loop, "core_start", 0)
        passes = _opt(loop, "num_passes", 1)
        visits = (L - core_len) + core_len * passes
    else:
        visits = L

    heads = tc["num_attention_heads"]
    kv_heads = tc.get("num_key_value_heads") or heads
    hd = tc.get("head_dim") or (H // max(1, heads))
    vocab = tc.get("vocab_size") or 128000

    inter = tc.get("moe_intermediate_size") or tc.get("intermediate_size") or 0
    n_active = _opt(tc, "num_experts_per_tok", 1) + _opt(tc, "n_shared_experts", 0)

    attn_params_visit = (heads * hd * 2 + kv_heads * hd * 2) * H
    moe_params_visit = n_active * 3 * H * inter
    head_params = vocab * H

    active_params_body = visits * (attn_params_visit + moe_params_visit)
    active_bytes_attn = visits * attn_params_visit * (attn_bpp / 8.0)
    active_bytes_moe = visits * moe_params_visit * (moe_bpp / 8.0)
    active_bytes_head = head_params * (head_bpp / 8.0)
    # ~6% overhead for loop gates, convs, routers, norms
    active_bytes_total = (active_bytes_attn + active_bytes_moe) * 1.06 + active_bytes_head

    bytes_state = 0.0
    if kv_bpp is not None:
        bytes_state = visits * ctx * 2 * kv_heads * hd * (kv_bpp / 8.0)
        active_bytes_total += bytes_state

    gpu = GPUS[gpu_key]
    bw_peak = gpu["bw_peak_gbs"] * 1e9
    bw_eff = gpu["bw_eff_gbs"] * 1e9

    undrafted_peak = bw_peak / active_bytes_total
    undrafted_eff = bw_eff / active_bytes_total

    # Active FLOPs per prompt token (matmul 2*P, plus approximate attention at 16k and 128k)
    base_flops_tok = 2.0 * (active_params_body + head_params)
    # Assume ~1/6 layers are global if local_layer_ids present, else all
    local_ids = tc.get("local_layer_ids") or []
    global_visits = max(1, visits - len(local_ids) * (visits // max(1, L))) if local_ids else visits
    attn_flops_16k = 2.0 * global_visits * 16384 * heads * hd
    attn_flops_128k = 2.0 * global_visits * 131072 * heads * hd

    tflops = gpu["tflops_mixed_eff"] * 1e12
    pf_16k_ceiling = tflops / (base_flops_tok + attn_flops_16k)
    pf_128k_ceiling = tflops / (base_flops_tok + attn_flops_128k)

    return {
        "schema": "roofline_v2",
        "architecture_mode": "standard",
        "model_type": cfg.get("model_type") or tc.get("model_type") or "unknown",
        "gpu_key": gpu_key,
        "gpu_name": gpu["name"],
        "bw_peak_gbs": gpu["bw_peak_gbs"],
        "bw_eff_gbs": gpu["bw_eff_gbs"],
        "tflops_mixed_eff": gpu["tflops_mixed_eff"],
        "vram_gib": gpu["vram_gib"],
        "hidden_size": H,
        "num_hidden_layers": L,
        "effective_visits": visits,
        "active_experts": n_active,
        "intermediate_size": inter,
        "moe_bpp": moe_bpp,
        "attn_bpp": attn_bpp,
        "head_bpp": head_bpp,
        "kv_bpp": kv_bpp,
        "ctx": ctx if kv_bpp is not None else None,
        "accept_per_round": accept_per_round,
        "active_params_body": active_params_body,
        "compute_active_params": active_params_body + head_params,
        "active_bytes_attn": active_bytes_attn,
        "active_bytes_moe": active_bytes_moe,
        "active_bytes_head": active_bytes_head,
        "active_bytes_state": bytes_state,
        "active_bytes_total": active_bytes_total,
        "decode_eff_tok_s": undrafted_eff,
        "decode_peak_tok_s": undrafted_peak,
        "decode_drafted_est_tok_s": undrafted_eff * accept_per_round * 0.55,
        "prefill_16k_tok_s": pf_16k_ceiling,
        "prefill_128k_tok_s": pf_128k_ceiling,
    }


def analyze_qwen4(
    cfg: dict,
    gpu_key: str,
    moe_bpp: float,
    attn_bpp: float,
    head_bpp: float,
    accept_per_round: float,
    dense_bpp: float | None = None,
    kv_bpp: float | None = None,
    gdn_state_bpp: float | None = None,
    ctx: int = 131072,
) -> dict:
    tc = cfg.get("text_config") or cfg
    H = tc["hidden_size"]
    L = tc["num_hidden_layers"]
    heads = tc["num_attention_heads"]
    kv_heads = tc.get("num_key_value_heads") or heads
    hd = tc.get("head_dim") or (H // max(1, heads))
    vocab = tc.get("vocab_size") or 248320

    layer_types = tc.get("layer_types") or []
    if layer_types:
        L_gdn = sum(1 for t in layer_types if t == "linear_attention")
        L_qsa = sum(1 for t in layer_types if t in ("full_attention", "indexed_attention"))
    else:
        interval = tc.get("full_attention_interval") or 4
        if interval <= 0:
            interval = 4
        L_qsa = L // interval
        L_gdn = L - L_qsa

    # QSA full_attention + sparse indexer
    q_mult = 2 if (tc.get("output_gate_type") == "sigmoid" or tc.get("attn_output_gate")) else 1
    qsa_proj_params = L_qsa * ((q_mult * heads * hd + 2 * kv_heads * hd) * H + H * heads * hd)
    idx_heads = _opt(tc, "indexer_n_heads", 4)
    idx_kvh = _opt(tc, "indexer_kv_heads", 1)
    idx_hd = _opt(tc, "indexer_head_dim", 128)
    qsa_small_params = L_qsa * ((idx_heads + idx_kvh) * idx_hd * H + 2 * hd + 2 * idx_hd)

    # GDN linear_attention
    nk = tc["linear_num_key_heads"]
    dk = tc["linear_key_head_dim"]
    nv = tc["linear_num_value_heads"]
    dv = tc["linear_value_head_dim"]
    kconv = _opt(tc, "linear_conv_kernel_dim", 4)
    kq = nk * dk
    vv = nv * dv
    gdn_proj_params = L_gdn * ((2 * kq + vv) * H + vv * H + H * vv)
    gdn_small_params = L_gdn * (2 * nv * H + (2 * kq + vv) * kconv + dv + 2 * nv)

    # Hyper-Connections (2 per layer + 1 final hyper_connection_mixer)
    hc_c = _opt(tc, "hc_count", 1)
    hc_r = _opt(tc, "hc_lowrank", 0)
    w_hc = hc_c * H
    n_hc_blocks = 2 * L
    hc_proj_params = (n_hc_blocks + 1) * (2 * hc_r * w_hc)
    hc_small_params = n_hc_blocks * (hc_c * w_hc + w_hc) + w_hc

    # MoE routed + shared expert + router
    n_exp = _opt(tc, "num_experts", 0)
    k_top = _opt(tc, "num_experts_per_tok", 1)
    moe_i = tc.get("moe_intermediate_size") or tc.get("intermediate_size") or 0
    sh_i = _opt(tc, "shared_expert_intermediate_size", 0)
    moe_routed_params = L * k_top * 3 * H * moe_i
    shared_proj_params = L * (3 * H * sh_i)
    router_small_params = L * (n_exp * H + (H if sh_i else 0))

    # PLE GPU-active dense projections (host-RAM ngram table excluded from compute-active)
    n_ple = len(tc.get("ple_layer_ids") or [])
    ple_dim = _opt(tc, "ple_embed_dim", H)
    ple_conv = _opt(tc, "ple_conv_kernel_size", 4)
    ple_proj_params = n_ple * (w_hc * ple_dim + H * ple_dim)
    ple_small_params = n_ple * (w_hc * ple_conv + 3 * w_hc)

    head_params = vocab * H

    dense_proj_params = gdn_proj_params + hc_proj_params + shared_proj_params
    protected_params = (
        qsa_small_params
        + gdn_small_params
        + hc_small_params
        + router_small_params
        + ple_proj_params
        + ple_small_params
    )
    active_params_body = qsa_proj_params + dense_proj_params + protected_params + moe_routed_params
    compute_active_params = active_params_body + head_params

    dense_eff_bpp = dense_bpp if dense_bpp is not None else attn_bpp
    gdn_eff_bpp = gdn_state_bpp if gdn_state_bpp is not None else 32.0

    bytes_qsa_proj = qsa_proj_params * (attn_bpp / 8.0)
    bytes_dense_proj = dense_proj_params * (dense_eff_bpp / 8.0)
    bytes_protected = protected_params * (16.0 / 8.0)
    bytes_moe = moe_routed_params * (moe_bpp / 8.0)
    bytes_head = head_params * (head_bpp / 8.0)

    bytes_state = 0.0
    if kv_bpp is not None:
        budget_raw = tc.get("indexer_budget")
        budget = ctx if budget_raw is None else min(ctx, budget_raw)
        comp = max(1, tc.get("indexer_compress_ratio") or 1)
        kv_elems_tok = L_qsa * 2 * kv_heads * hd
        gdn_state_elems = L_gdn * nv * dk * dv
        bytes_state = (
            budget * kv_elems_tok * (kv_bpp / 8.0)
            + (ctx / comp) * L_qsa * idx_kvh * idx_hd
            + 2.0 * gdn_state_elems * (gdn_eff_bpp / 8.0)
        )

    active_bytes_total = (
        bytes_qsa_proj
        + bytes_dense_proj
        + bytes_protected
        + bytes_moe
        + bytes_head
        + bytes_state
    )

    gpu = GPUS[gpu_key]
    bw_peak = gpu["bw_peak_gbs"] * 1e9
    bw_eff = gpu["bw_eff_gbs"] * 1e9
    undrafted_peak = bw_peak / active_bytes_total
    undrafted_eff = bw_eff / active_bytes_total

    # Prefill FLOPs per prompt token
    idx_budget_raw = tc.get("indexer_budget")
    idx_budget = 2048 if idx_budget_raw is None else idx_budget_raw
    idx_ratio = max(1, tc.get("indexer_compress_ratio") or 4)
    base_flops_tok = 2.0 * compute_active_params
    gdn_flops_tok = 4.0 * L_gdn * nv * dk * dv

    def prefill_flops_tok(seq_len: int) -> float:
        qsa_flops = 2.0 * L_qsa * min(seq_len, idx_budget) * heads * hd
        idx_flops = 1.0 * L_qsa * (seq_len / idx_ratio) * idx_heads * idx_hd
        return base_flops_tok + gdn_flops_tok + qsa_flops + idx_flops

    flops_16k = prefill_flops_tok(16384)
    flops_128k = prefill_flops_tok(131072)

    tflops = gpu["tflops_mixed_eff"] * 1e12
    pf_16k_ceiling = tflops / flops_16k
    pf_128k_ceiling = tflops / flops_128k

    return {
        "schema": "roofline_v2",
        "architecture_mode": "qwen4_moe",
        "model_type": cfg.get("model_type") or tc.get("model_type") or "qwen4_moe",
        "gpu_key": gpu_key,
        "gpu_name": gpu["name"],
        "bw_peak_gbs": gpu["bw_peak_gbs"],
        "bw_eff_gbs": gpu["bw_eff_gbs"],
        "tflops_mixed_eff": gpu["tflops_mixed_eff"],
        "vram_gib": gpu["vram_gib"],
        "hidden_size": H,
        "num_hidden_layers": L,
        "l_gdn": L_gdn,
        "l_qsa": L_qsa,
        "num_experts": n_exp,
        "num_experts_per_tok": k_top,
        "moe_intermediate_size": moe_i,
        "shared_expert_intermediate_size": sh_i,
        "hc_count": hc_c,
        "hc_lowrank": hc_r,
        "indexer_budget": idx_budget,
        "moe_bpp": moe_bpp,
        "attn_bpp": attn_bpp,
        "dense_bpp": dense_eff_bpp,
        "head_bpp": head_bpp,
        "kv_bpp": kv_bpp,
        "gdn_state_bpp": gdn_eff_bpp if kv_bpp is not None else None,
        "ctx": ctx if kv_bpp is not None else None,
        "accept_per_round": accept_per_round,
        "active_params_body": active_params_body,
        "compute_active_params": compute_active_params,
        "breakdown_params": {
            "qsa_proj": qsa_proj_params,
            "qsa_small": qsa_small_params,
            "gdn_proj": gdn_proj_params,
            "gdn_small": gdn_small_params,
            "hc_proj": hc_proj_params,
            "hc_small": hc_small_params,
            "moe_routed": moe_routed_params,
            "shared_proj": shared_proj_params,
            "router_small": router_small_params,
            "ple_proj": ple_proj_params,
            "ple_small": ple_small_params,
            "dense_proj": dense_proj_params,
            "protected": protected_params,
            "head": head_params,
        },
        "breakdown_bytes": {
            "qsa_proj": bytes_qsa_proj,
            "dense_proj": bytes_dense_proj,
            "protected": bytes_protected,
            "moe_routed": bytes_moe,
            "head": bytes_head,
            "state": bytes_state,
        },
        "active_bytes_total": active_bytes_total,
        "decode_eff_tok_s": undrafted_eff,
        "decode_peak_tok_s": undrafted_peak,
        "decode_drafted_est_tok_s": undrafted_eff * accept_per_round * 0.55,
        "prefill_flops_per_tok_16k": flops_16k,
        "prefill_flops_per_tok_128k": flops_128k,
        "prefill_16k_tok_s": pf_16k_ceiling,
        "prefill_128k_tok_s": pf_128k_ceiling,
    }


def analyze(
    cfg: dict,
    gpu_key: str,
    moe_bpp: float,
    attn_bpp: float,
    head_bpp: float,
    accept_per_round: float,
    dense_bpp: float | None = None,
    kv_bpp: float | None = None,
    gdn_state_bpp: float | None = None,
    ctx: int = 131072,
    emit_json: bool = False,
) -> dict:
    tc = cfg.get("text_config") or cfg
    if is_qwen4(cfg, tc):
        res = analyze_qwen4(
            cfg,
            gpu_key,
            moe_bpp,
            attn_bpp,
            head_bpp,
            accept_per_round,
            dense_bpp=dense_bpp,
            kv_bpp=kv_bpp,
            gdn_state_bpp=gdn_state_bpp,
            ctx=ctx,
        )
        text = _format_qwen4_report(res)
    else:
        res = analyze_standard(
            cfg,
            gpu_key,
            moe_bpp,
            attn_bpp,
            head_bpp,
            accept_per_round,
            dense_bpp=dense_bpp,
            kv_bpp=kv_bpp,
            gdn_state_bpp=gdn_state_bpp,
            ctx=ctx,
        )
        text = _format_standard_report(res)
    if not emit_json:
        print(text)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to model config.json")
    ap.add_argument("--gpu", default="sm120-300w", choices=list(GPUS.keys()))
    ap.add_argument("--moe-bpp", type=float, default=4.8, help="Effective bits/param for MoE (NVFP4+scales ~4.5-4.8)")
    ap.add_argument("--attn-bpp", type=float, default=8.1, help="Effective bits/param for attention (FP8 ~8.1, BF16=16)")
    ap.add_argument(
        "--dense-bpp",
        type=float,
        default=None,
        help="Effective bits/param for dense non-attention projections (GDN/HC/shared_expert); defaults to --attn-bpp",
    )
    ap.add_argument("--head-bpp", type=float, default=12.0, help="Effective bits/param for LM head (bf16x=12, bf16=16)")
    ap.add_argument("--accept", type=float, default=3.2, help="Expected accepted tokens/round with drafter")
    ap.add_argument(
        "--kv-bpp",
        type=float,
        default=None,
        help="Optional KV cache bpp (e.g. 16, 8, 2.25) to include decode state+KV read traffic",
    )
    ap.add_argument(
        "--gdn-state-bpp",
        type=float,
        default=None,
        help="GDN state bpp when --kv-bpp is set (defaults to 32.0; e.g. 8.0 for INT8)",
    )
    ap.add_argument("--ctx", type=int, default=131072, help="Context length for optional --kv-bpp state traffic calculation")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary to stdout instead of text")
    ap.add_argument("--json-out", type=str, default=None, help="Write JSON summary to file")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    res = analyze(
        cfg,
        args.gpu,
        args.moe_bpp,
        args.attn_bpp,
        args.head_bpp,
        args.accept,
        dense_bpp=args.dense_bpp,
        kv_bpp=args.kv_bpp,
        gdn_state_bpp=args.gdn_state_bpp,
        ctx=args.ctx,
        emit_json=args.json,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
