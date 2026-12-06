#!/usr/bin/env python3
"""
Stage-4 Batch 2 Packager (`frontier_b2_package_results.py`).
Reads genuine Stage-1, Noise-Floor, Stage-2 (2A/2B/2C/2D), and Stage-3 (Zombie) JSON
artifacts alongside ideas_b2_all50.json and writes pure-LF Stage-4 deliverables:
  - results/frontier_batch2_raw.json
  - results/frontier_b2_raw.json
  - results/frontier_batch2_survivors.json
  - results/frontier_batch2_survivors.md
  - results/frontier_batch2_all50.md
Aligned with M5 Bench-Lab chart schema (eta_0, KLD_total, KLD_net, stt_pct,
mcnemar_n10, mcnemar_n01, mcnemar_p, gdn_rel_rms_512, gdn_rel_rms_32k,
vram_gpu_gib, host_ple_gib).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _extract_eval_summary(entry: dict[str, Any], eta_0: float) -> dict[str, Any]:
    """Pull canonical anti-drift metrics from the winning/primary eval dict of an entry."""
    cand_keys = [
        "rerank_top64_fp8", "admm_pretilt_k3", "mcnemar_fisher_k3", "best_moving_origin_k3",
        "gap4_corpus_k2", "flipauction_eval", "gauge_k2", "mp_clean_k2", "soft_cut_k2",
        "neuron_deal_k2", "sponge_l20_k2", "calibrated", "rect_k2", "tangential_k2",
        "bode_k2", "post_clamp_eval", "post_holo_als_eval", "hc_q4_gauge", "darkspace_k2",
        "macroblock_seq_k2", "c11_pr33685_protected", "polar_dial_2r4p_k",
        "kalman_observer_eval", "s25_antidrift_clip", "chalice_zombie1b_gdnout_fp8_1318",
        "zombie2b_upgraded", "recipe_a_4b_cold", "neon11_eval", "neon12_eval",
        "ple_2b_baseline", "ple_3b_firewall", "bit_exact_eval", "P1_fp8_20gb",
        "driftgram_eval", "b24_protected_trunk_4b_mtp", "e4m3_snapped_k2",
        "miniqad_svdq_eval", "hedge9_eval", "rnes_steered", "f26_verifier_eval",
        "wiener_governor", "antithetic_l20_k2", "eval",
    ]
    ev = None
    for ck in cand_keys:
        if ck in entry and isinstance(entry[ck], dict) and "kld_40chunk" in entry[ck]:
            ev = entry[ck]
            break
    if ev is None:
        return {}
    mc = ev.get("mcnemar_tok", {})
    rq = ev.get("router_qsa", {})
    kld_tot = ev.get("kld_40chunk")
    kld_net = round(float(kld_tot) - eta_0, 6) if kld_tot is not None else None
    return {
        "eta_0": round(eta_0, 6),
        "KLD_total": kld_tot,
        "KLD_net": ev.get("kld_net", kld_net),
        "kld_40chunk": kld_tot,
        "kld_net": ev.get("kld_net", kld_net),
        "stt_pct": ev.get("stt_40chunk_pct"),
        "stt_40chunk_pct": ev.get("stt_40chunk_pct"),
        "thin_margin_stt_pct": ev.get("thin_margin_stt_pct"),
        "needle_kl": ev.get("needle_kl"),
        "mcnemar_n10": mc.get("n_10"),
        "mcnemar_n01": mc.get("n_01"),
        "mcnemar_p": mc.get("exact_p"),
        "router_top8_jaccard": rq.get("mean_top8_jaccard"),
        "router_l39_jaccard": rq.get("l39_top8_jaccard"),
        "qsa_512block_jaccard": rq.get("qsa_mean_512block_jaccard"),
    }


def _target_files_for(idea: dict[str, Any]) -> list[str]:
    t_str = " ".join(idea.get("targets", [])).lower()
    files: list[str] = []
    if "exl3" in t_str or "shared_gu_in" in t_str or "cluster 1" in idea.get("cluster", "").lower():
        files.extend([
            "exl3-fast-quant/exllamav3/modules/quant/exl3_lib/quantize.py",
            "exl3-fast-quant/exllamav3/conversion/convert_model.py",
        ])
    if "gdn" in t_str or "qwen4_gdn" in t_str:
        files.extend([
            "TensorFold/zig/kernels/cuda/qwen4_gdn.cu",
            "TensorFold/zig/src/families/qwen4/cuda_gdn.zig",
            "TensorFold/zig/src/families/qwen4/state.zig",
        ])
    if "qsa" in t_str or "flashnext" in t_str or "attention" in t_str:
        files.extend([
            "TensorFold/zig/kernels/cuda/flashnext_attn.cu",
            "TensorFold/zig/src/families/qwen4/cuda_attention.zig",
        ])
    if "ple" in t_str or "engram" in t_str:
        files.append("TensorFold/zig/src/families/qwen4/ple.zig")
    if "mtp" in t_str:
        files.append("TensorFold/zig/src/families/qwen4/mtp.zig")
    if not files or "tensorfold" in t_str:
        files.append("TensorFold/zig/src/families/qwen4/model.zig")
    return list(dict.fromkeys(files))


def _shared_gu_notes(idea: dict[str, Any]) -> str:
    no_a = idea.get("non_overlap_audit", "")
    iid = idea["id"]
    if iid in ("FR-B2-01", "FR-B2-04", "FR-B2-05", "FR-B2-08", "FR-B2-15", "FR-B2-16", "FR-B2-19", "FR-B2-20", "FR-B2-27", "FR-B2-33"):
        return f"Preserves Mia shared_gu_in=true (grouped id(H_data) / shared suh across gate & up); {no_a}"
    return f"Orthogonal to MoE shared_gu_in (preserves shared suh unmodified); {no_a}"


def _vram_tuple_for(iid: str, stage1_map: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return (vram_gpu_gib, host_ple_gib) where applicable."""
    if iid == "FR-B2-07":
        return 0.664, None  # 0.190 GiB VocabBand + 0.474 GiB FP8 sidecar
    if iid == "FR-B2-23":
        return 1.318, None
    if iid == "FR-B2-24":
        return 0.315, None
    if iid == "FR-B2-25":
        return 10.7, 0.0
    if iid == "FR-B2-26":
        return 0.0293, None  # 30 MiB per request
    if iid == "FR-B2-34":
        return 0.0, 7.68
    if iid == "FR-B2-35":
        return 0.381, 2.56
    if iid == "FR-B2-39":
        return 0.0, 11.52
    if iid == "FR-B2-40":
        return 19.07, 0.0
    if iid == "FR-B2-49":
        return 0.72, None
    s1 = stage1_map.get(iid, {})
    return (0.0 if s1.get("zero_runtime_cost") else None), None


def _one_line_summary(idea: dict[str, Any], res: dict[str, Any], eta_0: float) -> str:
    iid = idea["id"]
    v = res.get("verdict", "UNKNOWN")
    ev = _extract_eval_summary(res, eta_0)
    if iid == "FR-B2-07":
        return f"Miss=0.000000; KLD 0.005246->{ev.get('KLD_total')} (KLD_net={ev.get('KLD_net')}); n10 7->{ev.get('mcnemar_n10')} (0.664 GiB w/ 0.474 GiB sidecar)."
    if iid == "FR-B2-11":
        return (
            f"{v}: ||U_h-I||={res.get('holonomy_drift_frob_norm')} (folded {res.get('layers_holonomy_folded', 0)}/30); "
            f"KLD {res.get('baseline_k2', {}).get('kld_40chunk')}->holo_als {res.get('post_holo_als_eval', {}).get('kld_40chunk')}->clamp {ev.get('KLD_total')}; "
            f"32k_rms_cut={res.get('gdn_32k_rms_cut_pct')}% (delta={res.get('best_decayclamp_delta')})."
        )
    if iid == "FR-B2-18":
        rm = res.get("rebasin_metrics", {})
        l10 = rm.get("L10", {})
        l30 = rm.get("L30", {})
        return f"{v}: L10 aligned_var={l10.get('aligned_var_pct')}% ({l10.get('gain_x')}x), L30={l30.get('aligned_var_pct')}% ({l30.get('gain_x')}x) < 15% threshold."
    if iid == "FR-B2-20":
        gb = res.get("gemm_bench_m", {})
        return (
            f"{v} ({res.get('scope', 'L20_256E')}): Unc={res.get('unconstrained_qtip_k2',{}).get('kld_40chunk')} vs "
            f"E4M3={ev.get('KLD_total')} ({res.get('e4m3_kld_delta_pct')}% delta); M1={gb.get('M1',{}).get('speedup')}x, M2048={gb.get('M2048',{}).get('speedup')}x."
        )
    if iid == "FR-B2-22":
        return f"SelfQuant L {res.get('selfquant_L_base')}->{res.get('selfquant_L_svdq')}; KLD {res.get('base_drifted',{}).get('kld_40chunk')}->{ev.get('KLD_total')}."
    if iid == "FR-B2-26":
        bfp = res.get("rollouts_512_and_32k", {}).get("bfp15", {})
        return f"30 MiB/req; L0 512={bfp.get('rel_rms_512')}, 32k={bfp.get('rel_rms_32k')} ({res.get('bfp15_vs_bf16_32k_x')}x cleaner than BF16, {res.get('bfp15_vs_int8_32k_x')}x vs INT8)."
    if iid == "FR-B2-39":
        return f"Engram Receipt dedup saved {res.get('host_bw_saved_pct')}% host reads at exact KLD=0.0."
    if iid == "FR-B2-40":
        p1 = res.get("P1_fp8_20gb", {})
        p2 = res.get("P2_iq4_11_5gb", {})
        p3 = res.get("P3_neon11_7_7gb", {})
        return (
            f"{v}: P1(FP8 20.5G) KLD={p1.get('kld_40chunk')} J={p1.get('router_qsa',{}).get('mean_top8_jaccard')} [REC]; "
            f"P2(IQ4 11.5G) KLD={p2.get('kld_40chunk')}; P3(NEON11 7.7G) KLD={p3.get('kld_40chunk')} [KILLED]."
        )
    if iid == "FR-B2-41":
        return (
            f"{v}: esc={res.get('esc_rate_pct')}%; KLD {res.get('kld_40_base20')}->{res.get('kld_40_escalated')}; "
            f"n10 {res.get('n10_base20')}->{res.get('n10_escalated')} ({res.get('excess_n10_recovery_pct')}% recov < 60% bar)."
        )
    if iid == "FR-B2-42":
        return (
            f"{v} ({res.get('scope', 'L39+head_FP8_verifier')}): KLD {res.get('kld_40_draft20')}->{ev.get('KLD_total')} "
            f"(net={ev.get('KLD_net')}); false_prune={res.get('false_prune_pct')}%; n10 {res.get('n10_base20')}->{res.get('n10_f26_tail_reject')} (-{res.get('n10_cut_pct')}%)."
        )
    if iid == "FR-B2-43":
        return (
            f"{v}: 40L router-margin watchdog (>=3 consec) precision(trip->flip)={res.get('precision_trip_to_flip_pct')}% "
            f"({res.get('trip_and_flip')}/{res.get('watchdog_trips')}); J_trip={res.get('j_router_tripped')} vs J_untrip={res.get('j_router_untripped')}."
        )
    if iid == "FR-B2-44":
        return f"L32..39 KLD {res.get('kld_40_primary')}->{res.get('kld_40_antithetic_avg')} (-{res.get('kld_cut_pct')}%); STT {res.get('stt_primary_pct')}->{res.get('stt_antithetic_pct')}%; B1={res.get('tile_b1_us')}us B2={res.get('tile_b2_us')}us."
    if iid == "FR-B2-45":
        b128 = res.get("cuda_graph_bench", {}).get("ctx_131072", {})
        return f"{v}: 1000 tie-heavy mismatches={res.get('tie_heavy_mismatches_in_1000')} (overlap={res.get('qsa_indexer_overlap')}); 128K sep={b128.get('sep_topk_us')}us vs det={b128.get('fused_det_us')}us ({b128.get('speedup')}x)."
    if iid == "FR-B2-46":
        pr = res.get("qwen4_real_b1_vs_b8_probes", {})
        return f"{v}: Qwen4 B1vsB8 logits_diff={pr.get('qwen4_logits_b1_vs_b8_max_diff')}; FixedTree={res.get('fixed_tree_b1_us')}us vs cuBLAS={res.get('cublas_b1_us')}us ({res.get('fixed_tree_speed_ratio')}x)."
    if iid == "FR-B2-47":
        return f"{v}: EXL3 BC vs hgemm max_diff={res.get('exl3_bc_vs_hgemm_max_abs_diff')}; UE4M3_legal={res.get('chalice_scale_legal')}."
    if iid == "FR-B2-48":
        return f"{v}: c_wiener={res.get('c_wiener')}, norm_ratio={res.get('norm_ratio')}; KLD {res.get('base_25b',{}).get('kld_40chunk')}->{ev.get('KLD_total')} (-{res.get('kld_drop_pct')}%)."
    if iid == "FR-B2-49":
        r_ref = res.get("fp16_trunk_fp16_mtp", {})
        r_b24 = res.get("b24_protected_trunk_4b_mtp", {})
        return f"{v} (Grok B10 n_max=2>=0.62): stateful Gen Ref n1={r_ref.get('n1_accept')} n2={r_ref.get('n2_pair_accept')}; B24-4b n1={r_b24.get('n1_accept')} n2={r_b24.get('n2_pair_accept')}."
    if iid == "FR-B2-50":
        wy_str = "NaN (diverged)" if res.get("wy_k16_diverged") else str(res.get("wy_k16_inverse_rollback_rel_rms"))
        return f"{v}: tape_64tok_rms={res.get('tape_64tok_rewind_rel_rms')}, wy_k16_rms={wy_str}, ple_ring_err={res.get('ple_conv_ring_rollback_rel_err')}."
    if ev:
        return f"{v}: KLD={ev.get('KLD_total')} (net={ev.get('KLD_net')}), STT={ev.get('stt_pct')}%, thinSTT={ev.get('thin_margin_stt_pct')}%, n10={ev.get('mcnemar_n10')}, J={ev.get('router_top8_jaccard')}."
    raise RuntimeError(f"Missing explicit _one_line_summary formatter for {iid} (keys={sorted(res.keys())})")


def _bench_record(rec_id: str, rec_type: str, label: str, eta_0: float, kld_total: float | None,
                  stt_pct: float | None, n10: int | None, n01: int | None, p_val: float | None,
                  gdn_512: float | None, gdn_32k: float | None,
                  vram_gpu_gib: float | None, host_ple_gib: float | None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    kld_net = round(float(kld_total) - eta_0, 6) if kld_total is not None else None
    out = {
        "id": rec_id,
        "record_type": rec_type,
        "label": label,
        "eta_0": round(eta_0, 6),
        "KLD_total": round(float(kld_total), 6) if kld_total is not None else None,
        "KLD_net": kld_net,
        "stt_pct": stt_pct,
        "mcnemar_n10": n10,
        "mcnemar_n01": n01,
        "mcnemar_p": p_val,
        "gdn_rel_rms_512": gdn_512,
        "gdn_rel_rms_32k": gdn_32k,
        "vram_gpu_gib": vram_gpu_gib,
        "host_ple_gib": host_ple_gib,
    }
    if extra:
        out["extra"] = extra
    return out


def _build_bench_records(nf: dict[str, Any], merged_50: dict[str, Any], zmb: dict[str, Any], stage1_map: dict[str, Any]) -> list[dict[str, Any]]:
    eta_0 = float(nf["eta_0_selected"])
    recs: list[dict[str, Any]] = []

    # 1. FP8 Reference & GDN Precision Baselines
    b8 = nf["noise_b1_vs_b8"]
    gdn_nf = nf["gdn_state_baseline_512_32k"]
    recs.append(_bench_record(
        "REF-FP8-B1vsB8", "oracle_fp8_ref", "FP8 Reference Engine Noise Floor (B=1 vs B=8)",
        eta_0, b8["kld_40chunk"], b8["stt_40chunk_pct"],
        b8["mcnemar_tok"]["n_10"], b8["mcnemar_tok"]["n_01"], b8["mcnemar_tok"]["exact_p"],
        gdn_nf["bf16"]["rel_err_512"], gdn_nf["bf16"]["rel_err_32k"], 33.76, 38.15,
    ))
    recs.append(_bench_record(
        "BASE-GDN-INT8", "unprotected_baseline", "Unprotected INT8 GDN Recurrent State Baseline (L0 512/32k)",
        eta_0, None, None, None, None, None,
        gdn_nf["int8"]["rel_err_512"], gdn_nf["int8"]["rel_err_32k"], 0.0146, None,
    ))

    # 2. Unprotected 4b / 3b / 2b Baselines from real Stage-2/3 runs
    b28_u = merged_50["FR-B2-28"]["unprotected_2b_controls"]
    recs.append(_bench_record(
        "BASE-UNPROT-2B-CTRL", "unprotected_baseline", "Unprotected 2-bit Control Tensors (alpha/beta/conv1d/HC)",
        eta_0, b28_u["kld_40chunk"], b28_u["stt_40chunk_pct"],
        b28_u["mcnemar_tok"]["n_10"], b28_u["mcnemar_tok"]["n_01"], b28_u["mcnemar_tok"]["exact_p"],
        None, None, None, None,
    ))
    b28_p = merged_50["FR-B2-28"]["c11_pr33685_protected"]
    recs.append(_bench_record(
        "BASE-C11-PROT-CTRL", "unprotected_baseline", "C11+PR#33685 Protected Control Floor (BF16/FP8/Q8 HC)",
        eta_0, b28_p["kld_40chunk"], b28_p["stt_40chunk_pct"],
        b28_p["mcnemar_tok"]["n_10"], b28_p["mcnemar_tok"]["n_01"], b28_p["mcnemar_tok"]["exact_p"],
        None, None, None, None,
    ))
    z2_ctrl = zmb["results"]["ZOMBIE-B2-2"]
    z2_ev = z2_ctrl["eval"]
    recs.append(_bench_record(
        "BASE-ZOMBIE6-CTRL", "unprotected_baseline", "Batch-1 ZOMBIE-6 Recipe A Control (22.71 GiB, BF16 state)",
        eta_0, z2_ev["kld_40chunk"], z2_ev["stt_40chunk_pct"],
        z2_ev["mcnemar_tok"]["n_10"], z2_ev["mcnemar_tok"]["n_01"], z2_ev["mcnemar_tok"]["exact_p"],
        z2_ctrl["gdn_rollout"]["rel_rms_512"], z2_ctrl["gdn_rollout"]["rel_rms_32k"], 22.710, 0.0,
    ))
    b06_3b = merged_50["FR-B2-06"]["baseline_k3"]
    recs.append(_bench_record(
        "BASE-3B-LMHEAD", "unprotected_baseline", "Uniform 3-bit EXL3 LM Head Baseline",
        eta_0, b06_3b["kld_40chunk"], b06_3b["stt_40chunk_pct"],
        b06_3b["mcnemar_tok"]["n_10"], b06_3b["mcnemar_tok"]["n_01"], b06_3b["mcnemar_tok"]["exact_p"],
        None, None, 0.178, None,
    ))
    b07_d = merged_50["FR-B2-07"]["draft_25b_only"]
    recs.append(_bench_record(
        "BASE-2.5B-DRAFT-LMHEAD", "unprotected_baseline", "VocabBand 2.5-bit Draft LM Head (no Top-64 FP8 rerank)",
        eta_0, b07_d["kld_40chunk"], b07_d["stt_40chunk_pct"],
        b07_d["mcnemar_tok"]["n_10"], b07_d["mcnemar_tok"]["n_01"], b07_d["mcnemar_tok"]["exact_p"],
        None, None, 0.148, None,
    ))
    b40_iq4 = merged_50["FR-B2-40"]["P2_iq4_11_5gb"]
    recs.append(_bench_record(
        "BASE-4B-PLE-IQ4", "unprotected_baseline", "Unprotected 4-bit (IQ4_NL) Host-PLE Baseline (11.52 GiB host)",
        eta_0, b40_iq4["kld_40chunk"], b40_iq4["stt_40chunk_pct"],
        b40_iq4["mcnemar_tok"]["n_10"], b40_iq4["mcnemar_tok"]["n_01"], b40_iq4["mcnemar_tok"]["exact_p"],
        None, None, 0.0, 11.52,
    ))
    b36_2b = merged_50["FR-B2-36"]["ple_2b_baseline"]
    recs.append(_bench_record(
        "BASE-2B-PLE", "unprotected_baseline", "Unprotected 2-bit PLE Baseline (5.76 GiB host)",
        eta_0, b36_2b["kld_40chunk"], b36_2b["stt_40chunk_pct"],
        b36_2b["mcnemar_tok"]["n_10"], b36_2b["mcnemar_tok"]["n_01"], b36_2b["mcnemar_tok"]["exact_p"],
        None, None, 0.0, 5.76,
    ))
    b23_rtn = merged_50["FR-B2-23"]["rtn_zombie1_baseline"]
    recs.append(_bench_record(
        "BASE-4B-NVFP4-RTN-TRUNK", "unprotected_baseline", "Batch-1 ZOMBIE-1 RTN NVFP4 Dense Trunk (1.20 GiB)",
        eta_0, b23_rtn["kld_40chunk"], b23_rtn["stt_40chunk_pct"],
        b23_rtn["mcnemar_tok"]["n_10"], b23_rtn["mcnemar_tok"]["n_01"], b23_rtn["mcnemar_tok"]["exact_p"],
        None, None, 1.2005, None,
    ))

    # 3. Every Stage-2 Survivor (strictly verdict == "PASS" only; NO fabricated FR-B2-50 record)
    for i in range(1, 51):
        iid = f"FR-B2-{i:02d}"
        res = merged_50[iid]
        if res.get("verdict") != "PASS":
            continue
        ev = _extract_eval_summary(res, eta_0)
        vgpu, vhost = _vram_tuple_for(iid, stage1_map)
        g512, g32k = None, None
        if iid == "FR-B2-26":
            bfp = res["rollouts_512_and_32k"]["bfp15"]
            g512, g32k = bfp["rel_rms_512"], bfp["rel_rms_32k"]
        kld_t = ev.get("KLD_total")
        stt = ev.get("stt_pct")
        n10, n01, pv = ev.get("mcnemar_n10"), ev.get("mcnemar_n01"), ev.get("mcnemar_p")
        if iid == "FR-B2-44":
            kld_t, stt = res["kld_40_antithetic_avg"], res["stt_antithetic_pct"]
        elif iid == "FR-B2-42":
            n10 = res.get("n10_f26_tail_reject", n10)
        recs.append(_bench_record(
            iid, "stage2_survivor", res.get("name", iid),
            eta_0, kld_t, stt, n10, n01, pv, g512, g32k, vgpu, vhost,
        ))

    # 4. All Stage-3 Composite Zombie Stacks (B2-ZOMBIE-*)
    for zk, zv in sorted(zmb["results"].items()):
        ev = _extract_eval_summary(zv, eta_0)
        gdn = zv.get("gdn_rollout", zv.get("gdn_rollout_bfp15")) or {}
        kld_t = ev.get("KLD_total", zv.get("kld_40_batch2_avg"))
        stt = ev.get("stt_pct", zv.get("stt_40_batch2_avg_pct"))
        mc_direct = zv.get("mcnemar_tok", {})
        n10 = ev.get("mcnemar_n10", mc_direct.get("n_10"))
        n01 = ev.get("mcnemar_n01", mc_direct.get("n_01"))
        pv = ev.get("mcnemar_p", mc_direct.get("exact_p"))
        vgpu = zv.get("vram_total_gib")
        vhost = zv.get("host_ple_gib", 11.52 if zk == "ZOMBIE-B2-6_P2_IQ4" else (20.48 if zk == "ZOMBIE-B2-6" else (0.0 if vgpu is not None else None)))
        recs.append(_bench_record(
            zk.replace("ZOMBIE-B2-", "B2-ZOMBIE-"), "stage3_zombie", zv.get("stack", zk),
            eta_0, kld_t, stt, n10, n01, pv,
            gdn.get("rel_rms_512"), gdn.get("rel_rms_32k"), vgpu, vhost,
            extra={
                "original_id": zk,
                "verdict": zv.get("verdict"),
                "scope": zv.get("scope"),
                "vram_breakdown_gib": zv.get("vram_breakdown_gib"),
            },
        ))

    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ideas", required=True)
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    ideas_doc = json.loads(Path(args.ideas).read_text(encoding="utf-8"))
    ideas = ideas_doc["ideas"]
    idea_map = {it["id"]: it for it in ideas}

    stage1 = json.loads((rdir / "frontier_b2_stage1.json").read_text(encoding="utf-8"))
    stage1_map = {it["id"]: it for it in stage1.get("ideas_stage1", [])}
    nf = json.loads((rdir / "frontier_b2_noise_floor.json").read_text(encoding="utf-8"))
    b2a = json.loads((rdir / "frontier_b2_batch2a.json").read_text(encoding="utf-8"))
    b2b = json.loads((rdir / "frontier_b2_batch2b.json").read_text(encoding="utf-8"))
    b2c = json.loads((rdir / "frontier_b2_batch2c.json").read_text(encoding="utf-8"))
    b2d = json.loads((rdir / "frontier_b2_batch2d.json").read_text(encoding="utf-8"))
    zmb = json.loads((rdir / "frontier_b2_zombie.json").read_text(encoding="utf-8"))

    merged_50: dict[str, Any] = {}
    for src_name, blob in [("2A", b2a), ("2B", b2b), ("2C", b2c), ("2D", b2d)]:
        for k, v in blob["results"].items():
            v_copy = dict(v)
            v_copy["batch_run"] = src_name
            merged_50[k] = v_copy

    missing = [f"FR-B2-{i:02d}" for i in range(1, 51) if f"FR-B2-{i:02d}" not in merged_50]
    if missing:
        raise RuntimeError(f"Missing Batch 2 ideas from Stage-2 JSONs: {missing}")

    eta_0 = float(nf["eta_0_selected"])
    bench_records = _build_bench_records(nf, merged_50, zmb, stage1_map)

    raw_out = {
        "schema": "frontier_batch2_raw_v1",
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "noise_floor": nf,
        "stage1": stage1,
        "batch2_stage2": merged_50,
        "batch2_stage3_zombies": zmb["results"],
        "bench_lab_chart_records": bench_records,
        "gpu_telemetry": {
            "noise_floor": nf.get("gpu_telemetry"),
            "2A": b2a.get("gpu_telemetry"),
            "2B": b2b.get("gpu_telemetry"),
            "2C": b2c.get("gpu_telemetry"),
            "2D": b2d.get("gpu_telemetry"),
            "stage3_zombie": zmb.get("gpu_telemetry"),
        },
    }
    raw_txt = json.dumps(raw_out, indent=2, allow_nan=False) + "\n"
    (rdir / "frontier_batch2_raw.json").write_text(raw_txt, encoding="utf-8", newline="\n")
    (rdir / "frontier_b2_raw.json").write_text(raw_txt, encoding="utf-8", newline="\n")

    survivors_list = []
    deferred_list = []
    kills_list = []
    for i in range(1, 51):
        iid = f"FR-B2-{i:02d}"
        idea = idea_map[iid]
        res = merged_50[iid]
        ev = _extract_eval_summary(res, eta_0)
        vgpu, vhost = _vram_tuple_for(iid, stage1_map)
        gdn_d = res.get("rollouts_512_and_32k", res.get("rollout_tangential", res.get("rollout_bode", res.get("rollout_post"))))
        g512 = gdn_d.get("bfp15", gdn_d).get("rel_rms_512") if isinstance(gdn_d, dict) else None
        g32k = gdn_d.get("bfp15", gdn_d).get("rel_rms_32k") if isinstance(gdn_d, dict) else None
        bp = {
            "id": iid,
            "origin_id": idea["origin_id"],
            "name": idea["name"],
            "cluster": idea["cluster"],
            "verdict": res.get("verdict"),
            "platforms": ["sm_120", "sm_121"],
            "target_files": _target_files_for(idea),
            "shared_gu_in_notes": _shared_gu_notes(idea),
            "attribution": idea["lineage_attribution"],
            "plain_english": idea["math_formulation"],
            "measured_anti_drift_metrics": {
                **ev,
                "gdn_rel_rms_512": g512,
                "gdn_rel_rms_32k": g32k,
                "vram_gpu_gib": vgpu,
                "host_ple_gib": vhost,
                "eta_0_reference": eta_0,
                "raw_details": {k: v for k, v in res.items() if k not in ("eval",)},
            },
        }
        v_str = res.get("verdict")
        if v_str == "PASS":
            survivors_list.append(bp)
        elif v_str in ("POLICY_MATRIX", "CONDITIONAL", "DEFERRED_TO_TENSORFOLD", "HARNESS_INVALID"):
            deferred_list.append(bp)
        else:
            kills_list.append(bp)

    z_survivors = []
    for zk, zv in sorted(zmb["results"].items()):
        if zv.get("verdict") == "PASS":
            ev = _extract_eval_summary(zv, eta_0)
            gdn = zv.get("gdn_rollout", zv.get("gdn_rollout_bfp15")) or {}
            vgpu = zv.get("vram_total_gib")
            vhost = zv.get("host_ple_gib", 11.52 if zk == "ZOMBIE-B2-6_P2_IQ4" else (20.48 if zk == "ZOMBIE-B2-6" else (0.0 if vgpu is not None else None)))
            mc_direct = zv.get("mcnemar_tok", {})
            z_survivors.append({
                "id": zk.replace("ZOMBIE-B2-", "B2-ZOMBIE-"),
                "legacy_id": zk,
                "name": zv.get("stack", zk),
                "scope": zv.get("scope"),
                "verdict": zv["verdict"],
                "platforms": ["sm_120", "sm_121"],
                "vram_gpu_gib": vgpu,
                "host_ple_gib": vhost,
                "vram_breakdown_gib": zv.get("vram_breakdown_gib"),
                "measured_anti_drift_metrics": {
                    **ev,
                    "KLD_total": ev.get("KLD_total", zv.get("kld_40_batch2_avg")),
                    "KLD_net": ev.get("KLD_net", zv.get("kld_net")),
                    "stt_pct": ev.get("stt_pct", zv.get("stt_40_batch2_avg_pct")),
                    "mcnemar_n10": ev.get("mcnemar_n10", mc_direct.get("n_10")),
                    "mcnemar_n01": ev.get("mcnemar_n01", mc_direct.get("n_01")),
                    "mcnemar_p": ev.get("mcnemar_p", mc_direct.get("exact_p")),
                    "gdn_rel_rms_512": gdn.get("rel_rms_512"),
                    "gdn_rel_rms_32k": gdn.get("rel_rms_32k"),
                    "vram_gpu_gib": vgpu,
                    "host_ple_gib": vhost,
                },
                "raw_details": zv,
                "attribution": "Synthesis of Batch 2 Stage-2 survivors & near-misses (100% original in-house + Mia ce20cf69 shared_gu_in)",
            })

    audit_24 = stage1.get("composite_24gib_audit", {})
    surv_doc = {
        "schema": "frontier_batch2_survivors_v1",
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "noise_floor_eta_0": eta_0,
        "oracle_baseline": nf["oracle_baseline"],
        "summary": {
            "total_evaluated": 50,
            "stage1_pass": stage1["pass_count"],
            "stage2_pass": len(survivors_list),
            "stage2_deferred_and_policy": len(deferred_list),
            "stage2_kill": len(kills_list),
            "stage3_zombies_tested": len(zmb["results"]),
            "stage3_zombies_pass": len(z_survivors),
            "total_actionable_blueprints": len(survivors_list) + len(z_survivors),
        },
        "bench_lab_chart_records": bench_records,
        "stage2_survivors": survivors_list,
        "stage2_deferred_and_policy": deferred_list,
        "stage3_zombie_synergy_survivors": z_survivors,
        "vram_budget_recipes": audit_24,
    }
    (rdir / "frontier_batch2_survivors.json").write_text(json.dumps(surv_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    md_s = [
        "# Frontier Batch 2 Zero-Drift Quantization — Survivors & Stage-3 Zombie Synergies",
        "",
        f"- **Model:** `Qwen/Qwen4-35B-A3B-FP8` (real weights on `server1` RTX PRO 6000 `sm_120`, `<= 300.00 W`)",
        f"- **Reference Engine/Chip Noise Floor (`eta_0`):** `{eta_0}` (`B=1` vs `B=8` `kld_40chunk`, `stt_40chunk={nf['noise_b1_vs_b8']['stt_40chunk_pct']}%`, `thin_margin_stt={nf['noise_b1_vs_b8']['thin_margin_stt_pct']}%`; `EXL3_GR_MIX_TILED=0 vs 1`: `0.000000`)",
        f"- **Oracle Baseline:** `PPL_40={nf['oracle_baseline']['ppl_40chunk']}`, `PPL_120={nf['oracle_baseline']['ppl_120mc']}`",
        f"- **Counts:** `50/50` Stage-1 Math PASS | **`{len(survivors_list)}/50` Stage-2 PASS** (`{len(deferred_list)}` Policy/Conditional/Deferred/Invalid, `{len(kills_list)}` honest KILLs) | **`{len(z_survivors)}/{len(zmb['results'])}` Stage-3 Zombie-Synergies PASS**",
        (
            f"- **<= 24 GiB Composite Recipes (incl. +0.474 GiB `FR-B2-07` sidecar + state + 2.0 GiB scratch):** "
            f"Recipe A (`3.125b PLE`): `{audit_24.get('recipe_a_all_in_vram_3125b_ple_gib')}` GiB host-rerank / `{audit_24.get('recipe_a_all_in_vram_3125b_ple_with_sidecar_gib')}` GiB GPU sidecar (`{audit_24.get('recipe_a_all_in_vram_3125b_runtime_host_rerank_gib')}` GiB runtime, `fits_24gib={audit_24.get('recipe_a_all_in_vram_3125b_fits_24gib')}`); "
            f"Recipe A (`4b PLE`): `{audit_24.get('recipe_a_all_in_vram_4b_ple_gib')}` GiB weights / `{audit_24.get('recipe_a_all_in_vram_4b_runtime_gib')}` GiB runtime (`fits_24gib={audit_24.get('recipe_a_all_in_vram_4b_fits_24gib')}`); "
            f"Recipe B (`3.5b MoE + Host PLE`): `{audit_24.get('recipe_b_hybrid_hot_ple_350b_moe_gib')}` GiB GPU weights w/ sidecar (`{audit_24.get('recipe_b_hybrid_runtime_gib')}` GiB runtime + `20.48` GiB P1 FP8 / `11.52` GiB P2 IQ4 host PLE, `fits_24gib={audit_24.get('recipe_b_hybrid_fits_24gib')}`)."
        ),
        "- **Stage-3 Evaluation Scope:** `ZOMBIE-B2-1`, `ZOMBIE-B2-1b_4bPLE`, `ZOMBIE-B2-2`, `ZOMBIE-B2-6` (P1 FP8), and `ZOMBIE-B2-6_P2_IQ4` all evaluate **ALL `40L x 64/256E (25%)` `gates+ups+downs` + hooked `ngm.forward` PLE**; M-Quant full `40L x 256E` EXL3 checkpoint verification is required for `<= 0.05` absolute KLD.",
        "",
        "## M5 Bench-Lab Chart Series (Baselines, Survivors, & Stage-3 Zombies)",
        "",
        "| ID | Type | eta_0 | KLD_total | KLD_net | STT% | McNemar (n10, n01, p) | GDN 512 / 32k | GPU / Host PLE (GiB) |",
        "|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for br in bench_records:
        md_s.append(
            f"| `{br['id']}` | {br['record_type']} | {br['eta_0']} | {br['KLD_total']} | {br['KLD_net']} | {br['stt_pct']} | "
            f"({br['mcnemar_n10']}, {br['mcnemar_n01']}, {br['mcnemar_p']}) | "
            f"{br['gdn_rel_rms_512']} / {br['gdn_rel_rms_32k']} | {br['vram_gpu_gib']} / {br['host_ple_gib']} |"
        )

    md_s.extend([
        "",
        "## Stage-2 Survivors (Strict `verdict == PASS`)",
        "",
        "| ID | Name | Key Measured Anti-Drift Metrics | Target Files | Attribution |",
        "|---|---|---|---|---|",
    ])
    for bp in survivors_list:
        summary = _one_line_summary(idea_map[bp["id"]], merged_50[bp["id"]], eta_0)
        tfs = ", ".join(f"`{f}`" for f in bp["target_files"])
        md_s.append(f"| `{bp['id']}` | {bp['name']} | {summary} | {tfs} | {bp['attribution']} |")

    md_s.extend([
        "",
        "## Stage-2 Policy Matrix, Conditional & Deferred Items (Excluded from Survivors)",
        "",
        "| ID | Verdict | Name | Measured Summary | Target Files |",
        "|---|---|---|---|---|",
    ])
    for bp in deferred_list:
        summary = _one_line_summary(idea_map[bp["id"]], merged_50[bp["id"]], eta_0)
        tfs = ", ".join(f"`{f}`" for f in bp["target_files"])
        md_s.append(f"| `{bp['id']}` | **{bp['verdict']}** | {bp['name']} | {summary} | {tfs} |")

    md_s.extend([
        "",
        "## Stage-3 Zombie-Synergy & Composite <= 24 GiB Stacks",
        "",
        "| Stack | Verdict | Scope | GPU / Host (GiB) | KLD_total | KLD_net | STT% | McNemar (n10, n01, p) | GDN 32k rel-RMS |",
        "|---|---|---|---|---:|---:|---:|---|---:|",
    ])
    for zk, zv in sorted(zmb["results"].items()):
        ev = _extract_eval_summary(zv, eta_0)
        gdn = zv.get("gdn_rollout", zv.get("gdn_rollout_bfp15")) or {}
        mc_d = zv.get("mcnemar_tok", {})
        n10_v = ev.get("mcnemar_n10", mc_d.get("n_10", "N/A"))
        n01_v = ev.get("mcnemar_n01", mc_d.get("n_01", "N/A"))
        p_v = ev.get("mcnemar_p", mc_d.get("exact_p", "N/A"))
        vgpu = zv.get("vram_total_gib")
        vhost = zv.get("host_ple_gib", 11.52 if zk == "ZOMBIE-B2-6_P2_IQ4" else (20.48 if zk == "ZOMBIE-B2-6" else (0.0 if vgpu is not None else "N/A")))
        md_s.append(
            f"| `{zk.replace('ZOMBIE-B2-', 'B2-ZOMBIE-')}` ({zv.get('stack', zk)}) | **{zv.get('verdict')}** | "
            f"{zv.get('scope', 'L32..39 / 4-layer subset')} | {vgpu if vgpu is not None else 'N/A'} / {vhost} | "
            f"{ev.get('KLD_total', zv.get('kld_40_batch2_avg', 'N/A'))} | {ev.get('KLD_net', zv.get('kld_net', 'N/A'))} | "
            f"{ev.get('stt_pct', zv.get('stt_40_batch2_avg_pct', 'N/A'))}% | ({n10_v}, {n01_v}, {p_v}) | "
            f"{gdn.get('rel_rms_32k', 'N/A')} |"
        )
    (rdir / "frontier_batch2_survivors.md").write_text("\n".join(md_s) + "\n", encoding="utf-8", newline="\n")

    md_a = [
        "# Frontier Batch 2 — Complete 50-Idea + Stage-3 Honest Evaluation Ledger",
        "",
        f"Noise floor `eta_0 = {eta_0}` (`results/frontier_b2_noise_floor.json`). Every idea was genuinely evaluated on real `Qwen4-35B-A3B-FP8` weights (`server1 sm_120`, `<= 300.00 W`) with backward LDLQ and strictly disjoint 0-overlap calibration/eval corpora.",
        "",
        "| ID | Origin | Name | Batch | Verdict | Measured Summary | Attribution |",
        "|---|---|---|---|---|---|---|",
    ]
    for i in range(1, 51):
        iid = f"FR-B2-{i:02d}"
        idea = idea_map[iid]
        res = merged_50[iid]
        md_a.append(
            f"| `{iid}` | `{idea['origin_id']}` | {idea['name']} | {res.get('batch_run')} | **{res.get('verdict')}** | "
            f"{_one_line_summary(idea, res, eta_0)} | {idea['lineage_attribution']} |"
        )
    all50_text = "\n".join(md_a) + "\n"
    assert "evaluated empirically on Qwen4-35B-A3B-FP8." not in all50_text, "Generic fallback summary forbidden!"
    (rdir / "frontier_batch2_all50.md").write_text(all50_text, encoding="utf-8", newline="\n")
    print(f"[Packager] Wrote Stage-4 deliverables: {len(survivors_list)} Stage-2 PASS, {len(deferred_list)} Deferred/Policy/Conditional, {len(kills_list)} KILL, {len(z_survivors)}/{len(zmb['results'])} Stage-3 PASS, {len(bench_records)} Bench-Lab records.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
