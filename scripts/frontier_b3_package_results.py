#!/usr/bin/env python3
"""
Stage-4 Batch 3 Packager (`frontier_b3_package_results.py`).
Reads Stage-1 (results/frontier_b3_stage1.json), merged 50-idea catalog
(configs/frontier_b3_ideas_all50.json), Stage-2 (batch3a/3b/3c/3d), and
Stage-3 (frontier_b3_zombie.json), and writes pure-LF Stage-4 deliverables:
  - results/frontier_batch3_raw.json
  - results/frontier_b3_raw.json
  - results/frontier_batch3_survivors.json
  - results/frontier_batch3_survivors.md
  - results/frontier_batch3_all50.md
Enforces allow_nan=False, pure LF, explicit lineage_attribution on all 50,
strict honest verdict separation (PASS -> stage2_survivors;
DEFERRED_TO_TENSORFOLD / CONDITIONAL -> stage2_deferred_and_policy; KILL -> kills),
and zero generic fallback summaries.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt_signed(val: Any) -> str:
    if val is None:
        return "None"
    try:
        return f"{float(val):+g}"
    except (TypeError, ValueError):
        return str(val)


def _one_line_summary(iid: str, res: dict[str, Any]) -> str:
    v = res.get("verdict", "UNKNOWN")
    if iid == "FR-B3-01":
        return (
            f"{v}: [{res.get('scope')}] Chunk512={res.get('chunk512_4l_ms')}ms -> LayerMajor={res.get('layer_major_4l_ms')}ms "
            f"({res.get('speedup_x')}x, {res.get('extrap_40l_tok_s')} tok/s 40L); "
            f"MoE reads {res.get('moe_weight_reads_c512_gb')}->{res.get('moe_weight_reads_lm_gb')} GB "
            f"({res.get('moe_read_reduction_x')}x cut); extra_vram={res.get('extra_peak_vram_mib')}MiB; "
            f"KLD={res.get('kld_vs_chunk512')}, rand_ctrl_l2={res.get('neg_ctrl_random_bucket_rel_l2')}."
        )
    if iid == "FR-B3-02":
        return (
            f"{v}: Zipf skew {res.get('max_Me')}/{res.get('min_Me')} ({res.get('zipf_skew_ratio')}x); "
            f"static={res.get('static_grouped_gemm_ms')}ms vs TAIL-EXCHANGE={res.get('tail_exchange_persistent_ms')}ms "
            f"({res.get('speedup_x')}x = +{res.get('speedup_pct')}%); rel_l2={res.get('rel_l2_diff')}."
        )
    if iid == "FR-B3-03":
        us32 = res.get("triton_32cta_3stage_us", res.get("triton_32cta_us"))
        us192 = res.get("triton_192cta_p6_3stage_us", res.get("triton_192cta_p6_us"))
        return (
            f"{v}: Stage-3 mean_exit={round(float(res.get('mean_stage3_exit_frac', 0))*100, 1)}%; "
            f"diff_vs_fp32={res.get('max_abs_diff_vs_fp32_seq')}; "
            f"32CTA={us32}us vs 192CTA_3stage={us192}us ({res.get('wy_scan_speedup_x')}x)."
        )
    if iid == "FR-B3-04":
        return (
            f"{v}: real post-RMSNorm prefill rank r={res.get('mean_rank_r_eps2e3')}/2048 "
            f"(accepted={res.get('layers_accepted_lt_065d')}/40); 8K GEMM {res.get('dense_8k_ms')}->{res.get('factorized_8k_ms')}ms ({res.get('speedup_x')}x)."
        )
    if iid == "FR-B3-05":
        return (
            f"{v}: uint8 toggle_cut={res.get('bit_toggle_cut_pct')}%; ABBA Shuf={res.get('shuffled_power_w')}W ({res.get('shuffled_sm_mhz')}MHz) vs "
            f"TSP={res.get('tsp_sorted_power_w')}W ({res.get('tsp_sorted_sm_mhz')}MHz), "
            f"dW={res.get('power_drop_pct')}%, dRate={res.get('throughput_gain_pct')}%."
        )
    if iid == "FR-B3-06":
        ev = res.get("eval_shared_24", {})
        return (
            f"{v}: raw 2:4 kept={res.get('raw_24_kept_energy_pct')}%, balanced_perm={res.get('balanced_perm_24_kept_pct')}%; "
            f"2:4 MMA={res.get('sparse_mma_speedup_x')}x; KLD_net={ev.get('kld_net')}."
        )
    if iid == "FR-B3-07":
        return (
            f"{v}: outlier_frac={round(float(res.get('mean_outlier_frac', 0))*100, 1)}%; "
            f"attn rel_L2={res.get('mean_attn_rel_l2')}; 32K={res.get('qsa_32k_ms')}->{res.get('fmm_32k_ms')}ms ({res.get('speedup_x')}x)."
        )
    if iid == "FR-B3-08":
        ev = res.get("eval_bulk_a4_tail_a8", {})
        mc = ev.get("mcnemar_tok", {})
        return (
            f"{v}: LinearEXL3 M=1={res.get('m1_gemv_ms')}ms (parity={res.get('m1_parity_x')}x); "
            f"M=2048 fused={res.get('m2048_fused_exl3_ms', res.get('m2048_unfused_ms'))}ms -> rent_deq_mma={res.get('m2048_rent_mma_ms')}ms "
            f"({res.get('m2048_rent_speedup_x', res.get('m2048_speedup_x'))}x); bulk-A4/tail-A8 KLD_net={ev.get('kld_net')}, n10={mc.get('n_10')}, p={mc.get('exact_p')}."
        )
    if iid == "FR-B3-09":
        return (
            f"{v}: greedy mismatches={res.get('greedy_mismatches_in_2000')}/2000; "
            f"med|C|@256={res.get('median_survivors_256cols')}, @512={res.get('median_survivors_512cols')}; "
            f"eta512={res.get('median_eta512_ratio')}; cut={res.get('lm_head_byte_cut_pct')}%, {res.get('lm_head_speedup_x')}x."
        )
    if iid == "FR-B3-10":
        ev = res.get("eval_delta003", {})
        return (
            f"{v}: skip@0.03={res.get('weighted_channel_skip_pct_by_delta', {}).get('0.03')}%; "
            f"GEMV {res.get('dense_gemv_ms')}->{res.get('col_skip_gemv_ms')}ms ({res.get('gemv_speedup_x')}x); "
            f"KLD_net={ev.get('kld_net')}, n10={ev.get('mcnemar_tok', {}).get('n_10')}."
        )
    if iid == "FR-B3-11":
        return (
            f"{v}: FP8={res.get('fp8_tans_total_bpw')}bpw (H={res.get('fp8_exp_entropy_bits')}b, exact={res.get('fp8_bit_exact_roundtrip')}); "
            f"BF16={res.get('bf16_tans_total_bpw')}bpw (exact={res.get('bf16_bit_exact_roundtrip')}); "
            f"Triton={res.get('raw_gemv_ms')}->{res.get('tans_gemv_ms')}ms ({res.get('speedup_x')}x)."
        )
    if iid == "FR-B3-12":
        return (
            f"{v}: WHT diff={res.get('wht_max_diff')}, speed={res.get('wht_speedup_x')}x (wht_only_verified={res.get('wht_only_verified')}); "
            f"cold {res.get('cold_dram_payload_mib')}MiB GEMV diff={res.get('gemv_max_diff')}, 256B_pkt={res.get('inline_256b_pkt_gemv_ms', res.get('inline_256b_pkt_ms'))}ms "
            f"vs 3ptr={res.get('sep_3ptr_gemv_ms', res.get('sep_3ptr_ms'))}ms ({_fmt_signed(res.get('packet_bw_gain_pct'))}%)."
        )
    if iid == "FR-B3-13":
        return (
            f"{v}: mean unique trellis keys/32-lane warp U={res.get('mean_unique_states_per_32lane_warp')}/32 "
            f"(collision={res.get('warp_collision_rate_pct')}%)."
        )
    if iid == "FR-B3-14":
        return (
            f"{v}: best N_d={res.get('best_nd')} SMs vs 188 SMs gain={res.get('gain_vs_188sm_pct')}%; "
            f"B=1 decode power={res.get('decode_power_w')}W (<285W)."
        )
    if iid == "FR-B3-15":
        return (
            f"{v}: default={res.get('default_gather_ms')}ms rand={res.get('random_perm_ms')}ms "
            f"PH={res.get('ph_chain_ms')}ms ({res.get('gain_vs_default_pct')}% vs default)."
        )
    if iid == "FR-B3-16":
        return (
            f"{v}: {res.get('launches_collapsed')} (sep={res.get('sep_220_launches_ms')}ms -> triton150={res.get('seq_150_triton_ms')}ms / cublas150={res.get('seq_150_cublas_ms')}ms = {res.get('speedup_x')}x); "
            f"max_diff={res.get('max_abs_diff_vs_fp32')}; ABFT(out={res.get('abft_1000_bitflip_detect_pct')}%, wt={res.get('abft_1000_weight_bitflip_detect_pct')}%)."
        )
    if iid == "FR-B3-17":
        return (
            f"{v}: eager={res.get('eager_4l_32launches_ms')}ms -> collapsed={res.get('collapsed_single_launch_ms')}ms "
            f"(-{res.get('launch_collapse_cut_pct')}%); diff={res.get('max_abs_diff')}."
        )
    if iid == "FR-B3-18":
        return (
            f"{v}: host_sync={res.get('host_sync_4step_ms')}ms vs dev_loop={res.get('device_loop_4step_ms')}ms "
            f"(-{res.get('step_latency_cut_pct')}%)."
        )
    if iid == "FR-B3-19":
        return (
            f"{v}: held-out L(l-1) shadow-router top-6 recall={round(float(res.get('mean_heldout_top6_recall', 0))*100, 2)}% "
            f"(min={round(float(res.get('min_layer_recall', 0))*100, 1)}%, max={round(float(res.get('max_layer_recall', 0))*100, 1)}%)."
        )
    if iid == "FR-B3-20":
        return (
            f"{v}: ModeA exact INT8 hit={res.get('mode_a_exact_int8_hit_pct')}%, "
            f"ModeB Lipschitz hit={res.get('mode_b_lipschitz_eps005_hit_pct')}%, neg_ctrl={res.get('neg_ctrl_counter_hit_pct')}%."
        )
    if iid == "FR-B3-21":
        return (
            f"{v}: weights_cached={res.get('dflash2_weights_cached_locally')}; tap_hook={res.get('tap_hook_5x2048_ms')}ms; "
            f"5L BF16={res.get('dflash2_5l_bf16_round_ms')}ms FP8={res.get('dflash2_5l_fp8_round_ms')}ms."
        )
    if iid == "FR-B3-22":
        return (
            f"{v}: naive K=8 |U|={res.get('naive_k8_unique_experts_per_layer')} vs capped |U|={res.get('union_capped_unique_experts')} "
            f"(kept={res.get('mean_packed_nodes_under_cap')}) -> +{res.get('tokens_per_expert_byte_gain_pct')}% tok/GB."
        )
    if iid == "FR-B3-23":
        return (
            f"{v}: [{res.get('target_logits_source')}] ent={res.get('mean_target_entropy_nats')} nats, "
            f"top1={res.get('top1_match_pct')}%, p_acc={res.get('p_acc_by_ld')} (best={res.get('best_p_acc')})."
        )
    if iid == "FR-B3-24":
        return (
            f"{v}: GDN WY stitch rel_err={res.get('gdn_wy_stitch_rel_frob_err')}; "
            f"QSA RoPE rebase rel_err={res.get('qsa_rope_rebase_rel_err')}."
        )
    if iid == "FR-B3-25":
        return (
            f"{v}: OPUS-18 exact diff={res.get('ple_max_abs_diff')}; B=1 vram={res.get('vram_ple_ms')}ms "
            f"sync={res.get('sync_host_ple_ms')}ms async={res.get('async_overlap_host_ple_ms')}ms (gap={res.get('gap_vs_vram_pct')}%); "
            f"PF16k(64MiB) gap={res.get('prefill_16k_64mib_gap_pct')}%."
        )
    if iid == "FR-B3-26":
        return (
            f"{v}: 60-item n10 {res.get('base_60mc_n10')}->{res.get('gauge_orbit_k4_n10')} (-{res.get('n10_drop_pct')}%); "
            f"rho={res.get('cross_orbit_error_corr_rho')}; uniq_exp={res.get('mean_unique_experts_per_layer')}; B4 delta={res.get('b4_latency_delta_pct')}%."
        )
    if iid == "FR-B3-27":
        return (
            f"{v}: SC@5={res.get('sc5_acc_pct')}% vs REMC={res.get('parisi_remc_acc_pct')}% ({_fmt_signed(res.get('gain_pp'))} pp); "
            f"swap={res.get('swap_acceptance_pct')}%; neg_ctrl={res.get('neg_signflip_ctrl_acc_pct')}%."
        )
    if iid == "FR-B3-28":
        b = res.get("exl3_k2_ev", res.get("baseline_1625bpw_ev", {}))
        l = res.get("golay_leech24_ev", {})
        gain_k = res.get("kld_net_gain_vs_exl3_k2_pct", res.get("kld_net_gain_vs_1625_pct"))
        return (
            f"{v}: EXL3_K2 KLD_net={b.get('kld_net')} vs Leech24({res.get('bpw')}b) KLD_net={l.get('kld_net')} "
            f"({gain_k}% gain); GOLAY_LUT={res.get('golay_lut_bw_gbs')}GB/s ({res.get('golay_lut_pct_peak_bw')}% peak); n10 {b.get('mcnemar_tok', {}).get('n_10')}->{l.get('mcnemar_tok', {}).get('n_10')}."
        )
    if iid == "FR-B3-29":
        b = res.get("base_k2_ev", {})
        a = res.get("bilinear_antiphase_ev", {})
        return (
            f"{v}: SwiGLU MSE cut={res.get('heldout_swiglu_block_mse_cut_pct')}%; KLD_net {b.get('kld_net')}->{a.get('kld_net')} "
            f"(-{res.get('kld_net_cut_pct')}%); n10 {b.get('mcnemar_tok', {}).get('n_10')}->{a.get('mcnemar_tok', {}).get('n_10')}."
        )
    if iid == "FR-B3-30":
        return (
            f"{v}: L12 K=2 down_proj held-out MSE {res.get('indep_k2_down_mse')}->{res.get('coroute_ldlq_down_mse')} "
            f"(-{res.get('heldout_mse_drop_pct')}%)."
        )
    if iid == "FR-B3-31":
        return (
            f"{v}: F16_pts={res.get('hermitian_pts')} bpw={res.get('actual_bpw')} lvls={res.get('unique_levels')}; "
            f"scalar MSE={res.get('scalar_1504bpw_mse')} vs HERM={res.get('hermitian_a_mse')} ({res.get('mse_ratio_vs_scalar')}x) "
            f"vs rand={res.get('mse_rand_ctrl_31')} ({res.get('mse_ratio_vs_rand')}x)."
        )
    if iid == "FR-B3-32":
        return (
            f"{v}: hot-tile cos={res.get('mean_hot_tile_cosine')} (rand_ctrl={res.get('random_64x6_control_cosine')}); "
            f"fallback={res.get('fallback_rate_pct')}%."
        )
    if iid == "FR-B3-33":
        return (
            f"{v}: plurality={res.get('plurality_acc_pct')}% vs CECH-REPAIR={res.get('cech_repair_acc_pct')}% "
            f"({_fmt_signed(res.get('gain_pp'))} pp, rescued={res.get('minority_rescued')})."
        )
    if iid == "FR-B3-34":
        return (
            f"{v}: e-graph forced suffix fraction phi={res.get('forced_fraction_phi')} "
            f"({res.get('egraph_forced_tokens')}/{res.get('total_generated_tokens')} toks)."
        )
    if iid == "FR-B3-35":
        return (
            f"{v}: greedy={res.get('greedy_acc_pct')}% vs RREF={res.get('syzygy_rref_acc_pct')}% "
            f"(filled={res.get('filled_vars')}, wrong={res.get('wrong_fills')})."
        )
    if iid == "FR-B3-36":
        return (
            f"{v}: KLD_net base={res.get('base_2b_ev', {}).get('kld_net')} bias={res.get('bias_ctrl_ev', {}).get('kld_net')} "
            f"costate={res.get('costate_r1_ev', {}).get('kld_net')} neg={res.get('neg_flip_ctrl_ev', {}).get('kld_net')}; n10 drop={res.get('n10_drop_pct')}%."
        )
    if iid == "FR-B3-37":
        return (
            f"{v}: n=4096 real rank r={res.get('mean_effective_rank_at_relerr_1e2')}/2048 -> "
            f"real FLOP cut={res.get('real_mlp_flop_cut_pct')}%."
        )
    if iid == "FR-B3-38":
        return (
            f"{v}: [{res.get('index_type')}] 128K index={res.get('index_build_ms')}ms; exact={res.get('bwt_cone_exact_hits')} "
            f"(rev_ctrl={res.get('reversed_probe_ctrl_hits')}); max_tok={res.get('max_prompt_tokens')} peak_KV={res.get('peak_kv_pct_of_full')}%."
        )
    if iid == "FR-B3-39":
        return (
            f"{v}: fixed {res.get('ordinary_fixed')}->{res.get('gbs_fixed')}; "
            f"calls {res.get('ordinary_calls')}->{res.get('gbs_calls')} ({res.get('call_ratio_pct')}%); time={res.get('wall_time_ratio_pct')}%."
        )
    if iid == "FR-B3-40":
        return (
            f"{v}: steps={res.get('checked_algebraic_steps')}, false_rejects={res.get('false_rejects')}, "
            f"caught={res.get('caught_perturbed_errors')}, snap={res.get('bfp15_30mib_snapshot_copy_us')}us."
        )
    if iid == "FR-B3-41":
        return (
            f"{v}: oracle={res.get('oracle_needle_span')}, SDI_top2={res.get('sdi_top2_spans')} (R@2={res.get('sdi_recall_at_2')}), "
            f"Quest_top2={res.get('quest_top2_spans')} (R@2={res.get('quest_recall_at_2')})."
        )
    if iid == "FR-B3-42":
        return (
            f"{v}: alpha={res.get('calibrated_alpha_us')}us, real_pos({res.get('real_pos_count')}) spans={res.get('real_pos_n_spans')}; "
            f"best_base={res.get('best_baseline_real_ms')}ms -> DP={res.get('dp_coalesced_ms')}ms (-{res.get('gather_cut_vs_best_baseline_pct', res.get('gather_latency_cut_pct'))}%); "
            f"adv_reg={res.get('adversarial_gap_regression_pct')}%, byte_exact={res.get('byte_exact_verified')}, scratch={res.get('scratch_mib')}MiB."
        )
    if iid == "FR-B3-43":
        ev = res.get("eval_sgea_all10_qsa", res.get("eval_sgea_l35", {}))
        mc = ev.get("mcnemar_tok", {})
        return (
            f"{v}: 4% Vault capture={res.get('vault_4pct_needle_capture_pct')}% vs rand={res.get('random_4pct_ctrl_capture_pct')}%; "
            f"QSA({res.get('qsa_layers_hooked', 1)}/10) KLD_net={ev.get('kld_net')}, n10={mc.get('n_10')}, p={mc.get('exact_p')}."
        )
    if iid == "FR-B3-44":
        return (
            f"{v}: int16 inversion err={res.get('inversion_max_abs_err')}; compression={res.get('real_nonzero_compression_x')}x "
            f"(shuffled ratio={res.get('shuffled_ctrl_ratio')}x)."
        )
    if iid == "FR-B3-45":
        return (
            f"{v}: mean r_eff={res.get('mean_expert_effective_rank')}/2048; "
            f"2:1 superposed rel_MSE={res.get('mean_superposed_rel_mse')}."
        )
    if iid == "FR-B3-46":
        b = res.get("base_seq_k2_ev", {})
        d = res.get("depth_sd_ev", {})
        return (
            f"{v}: KLD_net {b.get('kld_net')}->{d.get('kld_net')} ({res.get('kld_net_drop_pct')}% drop); "
            f"n10 {b.get('mcnemar_tok', {}).get('n_10')}->{d.get('mcnemar_tok', {}).get('n_10')}."
        )
    if iid == "FR-B3-47":
        return (
            f"{v}: KLD_net base={res.get('base_k2_kld_net')} bksc={res.get('bksc_alone_kld_net')} "
            f"rand={res.get('rand_ctrl_kld_net')} rich={res.get('richardson_lam_1_15_kld_net')} (-{res.get('combined_kld_net_cut_pct')}%)."
        )
    if iid == "FR-B3-48":
        return (
            f"{v}: greedy={res.get('greedy_top1_acc_pct')}% cert={res.get('cert_acc_pct')}% ({_fmt_signed(res.get('gain_pp'))} pp); "
            f"early={res.get('early_certified_count')}/32, false_certs={res.get('false_certificates')}."
        )
    if iid == "FR-B3-49":
        j = res.get("jacobian_rvq_ev", {})
        u = res.get("unweighted_gp_I_ctrl_ev", {})
        return (
            f"{v}: JacRVQ(5.79G) KLD_net={j.get('kld_net')} J={j.get('router_qsa', {}).get('mean_top8_jaccard')} "
            f"vs Gp=I ctrl KLD_net={u.get('kld_net')} ({res.get('jac_vs_unweighted_kld_gain_pct')}% gain)."
        )
    if iid == "FR-B3-50":
        b = res.get("base_k2_ev", {})
        c = res.get("crest_gauge_ev", {})
        return (
            f"{v}: proxy_err {res.get('proxy_err_base')}->{res.get('proxy_err_crest')}; "
            f"KLD_net {b.get('kld_net')}->{c.get('kld_net')} ({res.get('kld_net_drop_pct')}% drop)."
        )
    raise RuntimeError(f"Missing explicit summary formatter for {iid}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ideas", default="configs/frontier_b3_ideas_all50.json")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--paused-on-pivot", action="store_true", help="Force Wave-1 PASS -> PAUSED_ON_FLASHNEXT_PIVOT even if metadata present.")
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    ideas_doc = json.loads(Path(args.ideas).read_text(encoding="utf-8"))
    ideas = ideas_doc["ideas"]
    idea_map = {it["id"]: it for it in ideas}

    stage1 = json.loads((rdir / "frontier_b3_stage1.json").read_text(encoding="utf-8"))
    b3a = json.loads((rdir / "frontier_b3_batch3a.json").read_text(encoding="utf-8"))
    b3b = json.loads((rdir / "frontier_b3_batch3b.json").read_text(encoding="utf-8"))
    b3c = json.loads((rdir / "frontier_b3_batch3c.json").read_text(encoding="utf-8"))
    b3d = json.loads((rdir / "frontier_b3_batch3d.json").read_text(encoding="utf-8"))
    zmb = json.loads((rdir / "frontier_b3_zombie.json").read_text(encoding="utf-8"))

    blobs = [("3A", b3a), ("3B", b3b), ("3C", b3c), ("3D", b3d)]
    stale_blobs = [src for src, blob in blobs if "eta_0_used" not in blob]
    zmb_stale = "eta_0_used" not in zmb
    paused_on_pivot = bool(args.paused_on_pivot or stale_blobs or zmb_stale)

    merged_50: dict[str, Any] = {}
    for src_name, blob in blobs:
        blob_is_stale = args.paused_on_pivot or ("eta_0_used" not in blob)
        for k, v in blob["results"].items():
            vc = dict(v)
            vc["batch_run"] = src_name
            if blob_is_stale and vc.get("verdict") == "PASS":
                vc["wave1_stale_verdict"] = "PASS"
                vc["verdict"] = "PAUSED_ON_FLASHNEXT_PIVOT"
                vc["remediation_status"] = "ITER2_SCRIPT_READY_GPU_PAUSED"
                vc["scope"] = (
                    f"Wave-1 run invalidated/unverified (eta_0={blob.get('eta_0')}); "
                    "Iter-2 script remediated on disk, GPU re-run paused on flashnext+DFlash2 pivot."
                )
            merged_50[k] = vc

    missing = [f"FR-B3-{i:02d}" for i in range(1, 51) if f"FR-B3-{i:02d}" not in merged_50]
    if missing:
        raise RuntimeError(f"Missing Batch 3 ideas from Stage-2 JSONs: {missing}")

    zmb_results: dict[str, Any] = {}
    for zk, zv in sorted(zmb["results"].items()):
        zvc = dict(zv)
        if (args.paused_on_pivot or zmb_stale) and (zvc.get("verdict") == "PASS" or zk.startswith("B3-ZOMBIE-2")):
            zvc["wave1_stale_verdict"] = zvc.get("verdict")
            zvc["verdict"] = "PAUSED_ON_FLASHNEXT_PIVOT"
            zvc["remediation_status"] = "ITER2_SCRIPT_READY_GPU_PAUSED"
            if zk.startswith("B3-ZOMBIE-2"):
                zvc["executed_on_target_silicon"] = False
                zvc["target_silicon_status"] = "PROJECTED_FROM_SM120_UNEXECUTED"
                zvc["scope_note"] = (
                    "Never executed on sm_121 Spark UMA; Wave-1 PASS invalidated by Auditor/Challenger; "
                    "Iter-2 script marks PROJECTED_FROM_SM120, re-run paused on flashnext+DFlash2 pivot."
                )
            else:
                zvc["scope_note"] = (
                    f"Wave-1 run invalidated (eta_0={zmb.get('eta_0')}, K=4 instead of K=3, hardcoded VRAM); "
                    "Iter-2 script remediated on disk, GPU re-run paused on flashnext+DFlash2 pivot."
                )
        zmb_results[zk] = zvc

    eta_0 = float(b3a.get("eta_0_used", 0.0 if paused_on_pivot else b3a["eta_0"]))
    eta_0_raw_input = float(b3a.get("eta_0_used", b3a["eta_0"]))
    eta_0_b1_vs_b8_ref = float(b3a.get("eta_0_b1_vs_b8_ref", 0.0071))
    raw_out = {
        "schema": "frontier_batch3_raw_v1",
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "paused_on_flashnext_pivot": paused_on_pivot,
        "stale_wave1_inputs": stale_blobs + (["ZOMBIE"] if zmb_stale else []),
        "eta_0": eta_0_raw_input,
        "eta_0_used": eta_0,
        "eta_0_raw_input": eta_0_raw_input,
        "eta_0_b1_vs_b8_ref": eta_0_b1_vs_b8_ref,
        "stage1": stage1,
        "batch3_stage2": merged_50,
        "batch3_stage3_zombies": zmb_results,
        "gpu_telemetry": {
            "3A": b3a.get("gpu_telemetry"),
            "3B": b3b.get("gpu_telemetry"),
            "3C": b3c.get("gpu_telemetry"),
            "3D": b3d.get("gpu_telemetry"),
            "stage3_zombie": zmb.get("gpu_telemetry"),
        },
    }
    raw_txt = json.dumps(raw_out, indent=2, allow_nan=False) + "\n"
    (rdir / "frontier_batch3_raw.json").write_text(raw_txt, encoding="utf-8", newline="\n")
    (rdir / "frontier_b3_raw.json").write_text(raw_txt, encoding="utf-8", newline="\n")

    def _extract_mcnemar_p(res_d: dict[str, Any]) -> float | None:
        for k, v_sub in res_d.items():
            if isinstance(v_sub, dict) and "mcnemar_tok" in v_sub:
                return v_sub["mcnemar_tok"].get("exact_p")
        return None

    survivors_list, paused_list, deferred_list, kills_list = [], [], [], []
    for i in range(1, 51):
        iid = f"FR-B3-{i:02d}"
        idea = idea_map[iid]
        res = merged_50[iid]
        v_str = res.get("verdict")
        bp = {
            "id": iid,
            "name": idea["name"],
            "part": idea.get("part"),
            "target_silicon": idea.get("target_silicon"),
            "verdict": v_str,
            "scope_note": res.get("scope", f"Stage-2 single-load real-weights evaluation on sm_120 (eta_0_used={eta_0})"),
            "eta_0_used": eta_0,
            "mcnemar_exact_p": _extract_mcnemar_p(res),
            "target_files": idea["target_files"],
            "lineage_attribution": idea["lineage_attribution"],
            "measured_summary": _one_line_summary(iid, res),
            "raw_metrics": res,
        }
        if v_str == "PASS":
            survivors_list.append(bp)
        elif v_str == "PAUSED_ON_FLASHNEXT_PIVOT":
            paused_list.append(bp)
        elif v_str in ("DEFERRED_TO_TENSORFOLD", "CONDITIONAL", "POLICY_MATRIX"):
            deferred_list.append(bp)
        else:
            kills_list.append(bp)

    z_survivors = []
    z_projected = []
    for zk, zv in sorted(zmb_results.items()):
        v_z = zv.get("verdict")
        if v_z == "PASS" and zv.get("executed_on_target_silicon", True) is True:
            z_survivors.append(zv)
        elif v_z in ("PAUSED_ON_FLASHNEXT_PIVOT", "PROJECTED_FROM_SM120", "DEFERRED_TO_SPARK", "CONDITIONAL"):
            z_projected.append(zv)

    surv_doc = {
        "schema": "frontier_batch3_survivors_v1",
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "paused_on_flashnext_pivot": paused_on_pivot,
        "noise_floor_eta_0": eta_0,
        "eta_0_used": eta_0,
        "eta_0_raw_input": eta_0_raw_input,
        "eta_0_b1_vs_b8_ref": eta_0_b1_vs_b8_ref,
        "physical_bars_to_beat": ideas_doc["physical_bars_to_beat"],
        "deoverlap_audit": stage1["deoverlap_audit"],
        "summary": {
            "total_evaluated": 50,
            "stage1_pass": stage1["pass_count"],
            "stage2_pass": len(survivors_list),
            "stage2_paused_on_flashnext_pivot": len(paused_list),
            "stage2_deferred_and_policy": len(deferred_list),
            "stage2_kill": len(kills_list),
            "stage3_zombies_tested": sum(1 for zv in zmb_results.values() if zv.get("executed_on_target_silicon", True)),
            "stage3_zombies_pass": len(z_survivors),
            "stage3_projected_or_paused": len(z_projected),
            "total_actionable_blueprints": len(survivors_list) + len(z_survivors),
        },
        "stage2_survivors": survivors_list,
        "stage2_paused_on_flashnext_pivot": paused_list,
        "stage2_deferred_and_policy": deferred_list,
        "stage3_zombie_synergy_survivors": z_survivors,
        "stage3_projected_or_conditional": z_projected,
        "stage3_all_stacks": zmb_results,
    }
    (rdir / "frontier_batch3_survivors.json").write_text(json.dumps(surv_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    md_s = [
        "# Frontier Batch 3 Speed Co-Design & Hourly Wave 1+2 — Survivors & Stage-3 Zombie Stacks",
        "",
        f"- **Model:** `Qwen/Qwen4-35B-A3B-FP8` (real weights & Triton/CUDA kernels on `server1` RTX PRO 6000 `sm_120`, `<= 300.00 W`)",
        f"- **Status:** `{'PAUSED_ON_FLASHNEXT_PIVOT' if paused_on_pivot else 'COMPLETED'}` (Iter-2 scripts remediated on disk; raw JSON inputs from Wave-1 `eta_0={eta_0_raw_input}` — zero Iter-2 GPU runs executed prior to `flashnext` + `DFlash2` pivot)",
        f"- **Noise Floor (`eta_0_used`):** `{eta_0}` policy for intra-batch `B=8 vs B=8` evaluations (`eta_0_raw_input = {eta_0_raw_input}`, `eta_0_b1_vs_b8_ref = {eta_0_b1_vs_b8_ref}`)",
        f"- **Evaluation Scope:** Stage-3 composite stacks evaluate `40L x 64/256E (25% MoE)` + hooked PLE/QSA on `sm_120`; `sm_121` Spark UMA remains unexecuted (`PROJECTED_FROM_SM120_UNEXECUTED`).",
        f"- **Counts:** `50/50` Stage-1 Math PASS | **`{len(survivors_list)}/50` Stage-2 Verified PASS** | **`{len(paused_list)}` PAUSED_ON_FLASHNEXT_PIVOT** (`{len(deferred_list)}` Deferred/Conditional, `{len(kills_list)}` honest KILLs) | **`{len(z_survivors)}/{surv_doc['summary']['stage3_zombies_tested']}` Executed Stage-3 Stacks Verified PASS** (`{len(z_projected)}` Paused/Projected)",
        f"- **W2-C02 De-Overlap:** `FR-B3-25` strictly `OPUS-18` (Side-Warp Host-PLE Overlap) + `ASTRA-17`; `FR-B3-42` strictly `W2-C02` (DP Coalesced QSA Span Gather).",
        "",
        "## Stage-2 Survivors (Strict Verified `verdict == PASS`)",
        "",
    ]
    if survivors_list:
        md_s.extend([
            "| ID | Silicon | Name | Measured Summary | Target Files | Lineage Attribution |",
            "|---|---|---|---|---|---|",
        ])
        for bp in survivors_list:
            tfs = ", ".join(f"`{f}`" for f in bp["target_files"])
            md_s.append(f"| `{bp['id']}` | {bp['target_silicon']} | {bp['name']} | {bp['measured_summary']} | {tfs} | {bp['lineage_attribution']} |")
    else:
        md_s.append("_None verified (`0/50`); all 13 Wave-1 PASS candidates were invalidated by Batch-3 Audit/Challenger and are marked `PAUSED_ON_FLASHNEXT_PIVOT` pending `flashnext`-native Phase-2 screening._")

    if paused_list:
        md_s.extend([
            "",
            "## Stage-2 Paused on `flashnext` Pivot (Wave-1 `PASS` Invalidated; Iter-2 Script Ready, No GPU Re-Run)",
            "",
            "| ID | Silicon | Name | Wave-1 Summary (DO NOT CITE AS PASS) | Scope / Remediation Note | Target Files |",
            "|---|---|---|---|---|---|",
        ])
        for bp in paused_list:
            tfs = ", ".join(f"`{f}`" for f in bp["target_files"])
            md_s.append(f"| `{bp['id']}` | {bp['target_silicon']} | {bp['name']} | {bp['measured_summary']} | {bp['scope_note']} | {tfs} |")

    md_s.extend([
        "",
        "## Stage-2 Deferred to TensorFold & Conditional Items (Isolated from Survivors)",
        "",
        "| ID | Verdict | Name | Measured Summary | Target Files |",
        "|---|---|---|---|---|",
    ])
    for bp in deferred_list:
        tfs = ", ".join(f"`{f}`" for f in bp["target_files"])
        md_s.append(f"| `{bp['id']}` | **{bp['verdict']}** | {bp['name']} | {bp['measured_summary']} | {tfs} |")

    md_s.extend([
        "",
        "## Stage-3 Speed x Zero-Drift Composite Zombie Stacks (Executed on sm_120)",
        "",
        "| Stack | Verdict | Proj GPU / Host (GiB) | Eval40 tok/s | KLD_total | KLD_net | STT% | McNemar (n10, n01, p) | GDN 32k rel-RMS |",
        "|---|---|---|---:|---:|---:|---:|---|---:|",
    ])
    for zk, zv in sorted(zmb_results.items()):
        if not zv.get("executed_on_target_silicon", True) or zv.get("verdict") in ("PAUSED_ON_FLASHNEXT_PIVOT", "PROJECTED_FROM_SM120", "DEFERRED_TO_SPARK", "CONDITIONAL"):
            continue
        ev = zv.get("eval", {})
        mc = ev.get("mcnemar_tok", {})
        gdn = zv.get("gdn_rollout", {})
        v_gpu = zv.get("projected_vram_gpu_gib", zv.get("vram_gpu_gib"))
        v_host = zv.get("projected_host_ple_gib", zv.get("host_ple_gib"))
        toks_str = str(zv.get("composed_eval40_tok_s", "-"))
        md_s.append(
            f"| `{zk}` | **{zv['verdict']}** | {v_gpu} / {v_host} | {toks_str} | "
            f"{ev.get('kld_40chunk')} | {ev.get('kld_net')} | {ev.get('stt_40chunk_pct')}% | "
            f"({mc.get('n_10')}, {mc.get('n_01')}, {mc.get('exact_p')}) | {gdn.get('rel_rms_32k')} |"
        )

    if z_projected:
        md_s.extend([
            "",
            "## Stage-3 Paused / Projected Stacks (Unverified or Unexecuted on Target Silicon)",
            "",
            "| Stack | Verdict | Proj GPU / Host (GiB) | Proxy Eval40 tok/s | Proxy KLD_net | Proxy McNemar (n10, n01, p) | Proxy GDN 32k | Scope Note |",
            "|---|---|---|---:|---:|---|---:|---|",
        ])
        for zv in z_projected:
            ev = zv.get("eval_sm120_proxy", zv.get("eval", {}))
            mc = ev.get("mcnemar_tok", {})
            gdn = zv.get("gdn_rollout_sm120_proxy", zv.get("gdn_rollout", {}))
            v_gpu = zv.get("projected_vram_gpu_gib", zv.get("vram_gpu_gib"))
            v_host = zv.get("projected_host_ple_gib", zv.get("host_ple_gib"))
            toks_str = str(zv.get("composed_eval40_tok_s_sm120_proxy", zv.get("composed_eval40_tok_s", "-")))
            md_s.append(
                f"| `{zv.get('id', 'UNKNOWN')}` | **{zv['verdict']}** | {v_gpu} / {v_host} | {toks_str} | "
                f"{ev.get('kld_net')} | ({mc.get('n_10')}, {mc.get('n_01')}, {mc.get('exact_p')}) | "
                f"{gdn.get('rel_rms_32k')} | {zv.get('scope_note')} |"
            )

    (rdir / "frontier_batch3_survivors.md").write_text("\n".join(md_s) + "\n", encoding="utf-8", newline="\n")

    md_a = [
        "# Frontier Batch 3 — Complete 50-Idea + Stage-3 Honest Evaluation Ledger",
        "",
        f"Status: `{'PAUSED_ON_FLASHNEXT_PIVOT' if paused_on_pivot else 'COMPLETED'}`. Policy noise floor `eta_0_used = {eta_0}` (`B=8 vs B=8`; raw Wave-1 input `eta_0 = {eta_0_raw_input}`, `eta_0_b1_vs_b8_ref = {eta_0_b1_vs_b8_ref}`). All 13 Wave-1 `PASS` items are marked `PAUSED_ON_FLASHNEXT_PIVOT` (NEVER cited as verified `PASS`); `4` `DEFERRED_TO_TENSORFOLD` and `33` honest `KILL`s remain recorded.",
        "",
        "| ID | Batch | Silicon | Name | Verdict | Measured Summary | Lineage Attribution |",
        "|---|---|---|---|---|---|---|",
    ]
    for i in range(1, 51):
        iid = f"FR-B3-{i:02d}"
        idea = idea_map[iid]
        res = merged_50[iid]
        md_a.append(
            f"| `{iid}` | {res.get('batch_run')} | {idea.get('target_silicon')} | {idea['name']} | "
            f"**{res.get('verdict')}** | {_one_line_summary(iid, res)} | {idea['lineage_attribution']} |"
        )
    all50_txt = "\n".join(md_a) + "\n"
    (rdir / "frontier_batch3_all50.md").write_text(all50_txt, encoding="utf-8", newline="\n")
    print(
        f"[Packager B3] Wrote Stage-4 deliverables (paused_on_pivot={paused_on_pivot}): "
        f"{len(survivors_list)} Stage-2 PASS, {len(paused_list)} PAUSED_ON_FLASHNEXT_PIVOT, "
        f"{len(deferred_list)} Deferred/Conditional, {len(kills_list)} KILL, "
        f"{len(z_survivors)}/{len(zmb_results)} Stage-3 PASS."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
