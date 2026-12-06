#!/usr/bin/env python3
"""
Stage-3 Batch 2 Zombie-Synergy & Composite Anti-Drift Stack Evaluator (`frontier_b2_zombie.py`).
Tests 6 orthogonal Zombie-Synergy & Composite <= 24 GiB Anti-Drift combinations on real
Qwen/Qwen4-35B-A3B-FP8 weights (server1 sm_120) against ZOMBIE-6 and FP8/FP16 baselines.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontier_b2_common import (  # noqa: E402
    build_disjoint_eval_and_cal,
    eval_anti_drift_suite,
    query_gpu_telemetry,
)
from quant_qwen4_common import patch_exllamav3_qwen4  # noqa: E402
from quant_qwen4_frontier_ops import quantize_bfp15_block32, snap_ue4m3_e2m1  # noqa: E402


def _set_fp16_w(lin: Any, w_new: torch.Tensor) -> None:
    from exllamav3.modules.quant import LinearFP16Packed

    assert not isinstance(lin.inner, LinearFP16Packed), "LinearFP16Packed cannot be mutated in place; disable packed_fp16_source"
    lin.inner.weight.data.copy_(w_new.to(dtype=lin.inner.weight.dtype, device=lin.inner.weight.device))


def _fp8_rt(w: torch.Tensor) -> torch.Tensor:
    orig_dtype, orig_shape = w.dtype, w.shape
    flat = w.float().reshape(-1)
    n = flat.numel()
    pad = (128 - (n % 128)) % 128
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, 128)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = 448.0 / amax
    dq = ((g * sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() / sc).reshape(-1)[:n]
    return dq.view(orig_shape).to(orig_dtype)


def _uniform_nbits(w: torch.Tensor, bits: float, gs: int = 64) -> torch.Tensor:
    orig_dtype, orig_shape = w.dtype, w.shape
    flat = w.float().reshape(-1)
    n = flat.numel()
    pad = (gs - (n % gs)) % gs
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, gs)
    levels = max(3, int(round(2.0 ** bits)))
    mn, mx = g.amin(dim=-1, keepdim=True), g.amax(dim=-1, keepdim=True)
    sc = ((mx - mn) / (levels - 1)).clamp_min(1e-8)
    dq = (torch.round((g - mn) / sc).clamp(0, levels - 1) * sc + mn).reshape(-1)[:n]
    return dq.view(orig_shape).to(orig_dtype)


def _chalice_nvfp4(w: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    orig_shape, orig_dtype = w.shape, w.dtype
    flat = w.float().reshape(-1)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, block_size)
    e2m1 = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w.device)
    blk_max = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    best_q, best_err = None, None
    for mult in (0.75, 0.88, 1.0):
        s = (blk_max * mult / 6.0).to(torch.float8_e4m3fn).float().clamp_min(1e-8)
        nm = (g / s).clamp(-6.0, 6.0)
        idx = torch.argmin((nm.unsqueeze(-1) - e2m1).abs(), dim=-1)
        cand = e2m1[idx] * s
        err = (cand - g).square().sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_q = err, cand
        else:
            m = err < best_err
            best_err = torch.where(m, err, best_err)
            best_q = torch.where(m, cand, best_q)
    return best_q.reshape(-1)[:n].view(orig_shape).to(orig_dtype)


def _q_exl3_deq(cfg: Any, w: torch.Tensor, H_d: dict[str, Any], K: int, seed: int, dev: torch.device,
                shared_in: dict[str, Any] | None = None) -> tuple[torch.Tensor, float]:
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    qa = {
        "K": K, "seed": seed, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True,
        "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True,
        "devices": [dev], "device_ratios": None,
    }
    if shared_in is not None:
        qa["shared_in"] = shared_in
    if not H_d.get("finalized", False):
        H_d = {**H_d, "H": H_d["H"].clone()}
    wq, pe, _ = quantize_exl3(w.float().to(dev).clone(), H_d, qa, True)
    return wq.float(), float(pe)


def _q_exl3_batch_deq(cfg: Any, mats_cpu_half: list[torch.Tensor], hdatas: list[dict[str, Any]],
                      K: int, seeds: list[int], dev: torch.device,
                      shared_in: dict[str, Any] | None = None) -> tuple[list[torch.Tensor], float]:
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch

    if hdatas and all(hd is hdatas[0] for hd in hdatas):
        if not hdatas[0].get("finalized", False):
            hd0 = {**hdatas[0], "H": hdatas[0]["H"].clone()}
            hdatas = [hd0] * len(hdatas)
    else:
        hdatas = [{**hd, "H": hd["H"].clone()} if not hd.get("finalized", False) else hd for hd in hdatas]

    qas = []
    for s in seeds:
        qa = {
            "K": K, "seed": s, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True,
            "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True,
            "devices": [dev], "device_ratios": None,
        }
        if shared_in is not None:
            qa["shared_in"] = shared_in
        qas.append(qa)
    res = quantize_exl3_batch(list(mats_cpu_half), hdatas, qas)
    in_f, out_f = mats_cpu_half[0].shape
    out_w, errs = [], []
    for pe, tens in res:
        errs.append(float(pe))
        lin_q = LinearEXL3(
            cfg, in_f, out_f,
            suh=tens["suh"].to(dev), svh=tens["svh"].to(dev),
            trellis=tens["trellis"].to(dev), mcg=tens["mcg"].to(dev),
            out_dtype=torch.half,
        )
        out_w.append(lin_q.get_weight_tensor().float())
    return out_w, sum(errs) / max(1, len(errs))


def _compute_shared_rms_from_list(gu_weights: list[tuple[torch.Tensor, torch.Tensor]], dev: torch.device) -> torch.Tensor:
    hidden = gu_weights[0][0].shape[0]
    row_sq = torch.zeros((hidden,), dtype=torch.float64, device=dev)
    for gw_c, uw_c in gu_weights:
        for wc in (gw_c, uw_c):
            W = wc.to(dev, dtype=torch.float32)
            osc = W.square().mean(dim=0, keepdim=True).sqrt()
            m = osc.mean().item()
            W_os = (W / (osc / m).clamp_min(1e-30)) if m > 1e-30 else W
            row_sq += W_os.square().mean(dim=1, dtype=torch.float64)
    srms = (row_sq / float(2 * len(gu_weights))).sqrt().float().view(hidden, 1).contiguous()
    srms[srms.abs() < 1e-30] = 0.1
    return srms


def _hc_extract(hc: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    down = hc.down_h.detach().cpu().clone()
    inj = hc.inject_h.detach().cpu().clone() if getattr(hc, "inject_h", None) is not None else None
    if getattr(hc, "up_h", None) is not None:
        up = hc.up_h.detach().cpu().clone()
    else:
        up = hc.upx_h.permute(0, 1, 3, 2).reshape(hc.hc_mult * hc.hidden_size, hc.rank).detach().cpu().clone()
    return down, up, inj


def _eval_gdn_rollout_l0(gdn_mod: Any, qkv_w_override: torch.Tensor | None, X_seq: torch.Tensor,
                         dev: torch.device, state_mode: str = "fp32", w_qkv_fp_orig: torch.Tensor | None = None) -> dict[str, float]:
    la = gdn_mod.attn
    nk, nv = int(la.num_k_heads), int(la.num_v_heads)
    dk, dv = int(la.k_head_dim), int(la.v_head_dim)
    with torch.no_grad():
        w_qkv_fp = (w_qkv_fp_orig if w_qkv_fp_orig is not None else la.qkv_proj.inner.weight.data).to(dev).float()
        w_a = la.a_proj.inner.weight.data.to(dev).float()
        w_b = la.b_proj.inner.weight.data.to(dev).float()
        qkv_fp = X_seq @ w_qkv_fp
        qkv_q = X_seq @ (qkv_w_override if qkv_w_override is not None else la.qkv_proj.inner.weight.data.to(dev).float())
        a = X_seq @ w_a
        b = X_seq @ w_b
        g_d = torch.exp(-torch.exp(la.a_log.float().to(dev)) * F.softplus(a + la.dt_bias.float().to(dev)))
        beta = torch.sigmoid(b)
        k_fp = F.normalize(qkv_fp[:, nk * dk : 2 * nk * dk].view(-1, nk, dk), dim=-1).repeat_interleave(nv // nk, dim=1)
        v_fp = qkv_fp[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(-1, nv, dv)
        k_q = F.normalize(qkv_q[:, nk * dk : 2 * nk * dk].view(-1, nk, dk), dim=-1).repeat_interleave(nv // nk, dim=1)
        v_q = qkv_q[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(-1, nv, dv)
        ang_err = float((1.0 - (k_fp * k_q).sum(dim=-1)).mean().item())

        def _sim(steps: int) -> float:
            s_fp = torch.zeros((nv, dk, dv), dtype=torch.float32, device=dev)
            s_c = torch.zeros_like(s_fp)
            T = k_fp.shape[0]
            for t in range(steps):
                idx = t % T
                kt_f, vt_f, gt, bt = k_fp[idx], v_fp[idx], g_d[idx].view(nv, 1, 1), beta[idx].view(nv, 1)
                kt_c, vt_c = k_q[idx], v_q[idx]
                pf = torch.bmm(s_fp.transpose(1, 2), kt_f.unsqueeze(-1)).squeeze(-1)
                s_fp = gt * s_fp + torch.einsum("hd,he->hde", kt_f, bt * (vt_f - pf))
                pc = torch.bmm(s_c.transpose(1, 2), kt_c.unsqueeze(-1)).squeeze(-1)
                s_c = gt * s_c + torch.einsum("hd,he->hde", kt_c, bt * (vt_c - pc))
                if state_mode == "bf16":
                    s_c = s_c.bfloat16().float()
                elif state_mode == "bfp15":
                    s_c = quantize_bfp15_block32(s_c)
            return float((s_c - s_fp).norm() / s_fp.norm().clamp_min(1e-8))

        return {"ang_err": round(ang_err, 6), "rel_rms_512": round(_sim(512), 6), "rel_rms_32k": round(_sim(32768), 6)}


def _capture_mlp_inputs(model: Any, layers: list[int], cal_toks: torch.Tensor, dev: torch.device) -> dict[int, torch.Tensor]:
    acts: dict[int, list[torch.Tensor]] = {li: [] for li in layers}
    hooks = []
    for mod in model.modules:
        li = getattr(mod, "layer_idx", -1)
        if li in acts:
            orig = mod.mlp.forward
            hooks.append((mod.mlp, orig))
            def _mk(l_i: int, fn: Any):
                def _hk(x, p, out_dtype=None):
                    acts[l_i].append(x.reshape(-1, x.shape[-1]).detach().float().cpu())
                    return fn(x, p, out_dtype)
                return _hk
            mod.mlp.forward = _mk(li, orig)
    try:
        with torch.no_grad():
            for r in range(min(4, cal_toks.shape[0])):
                model.forward(cal_toks[r : r + 1])
    finally:
        for obj, fn in hooks:
            obj.forward = fn
    return {li: torch.cat(v, dim=0).to(dev) for li, v in acts.items() if v}


def run_zombie_b2_1_2_6_stacks(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device, cal_dir: str) -> dict[str, Any]:
    """
    ZOMBIE-B2-1: Recipe A (3.125b PLE, 21.433 GiB w/ sidecar or 20.959 GiB w/ host-pinned rerank, <=24 GiB runtime)
    ZOMBIE-B2-1b_4bPLE: Recipe A (4b PLE, 23.455 GiB w/ sidecar -> ~25.8 GiB runtime > 24 GiB, transparent comparison)
    ZOMBIE-B2-2: ZOMBIE-6 Control (Wiki-only, plain 3b lm_head, BF16 GDN state, 22K Zipf 4b PLE, same 40L x 64E g+u+d)
    ZOMBIE-B2-6: Recipe B (17.493 GiB GPU w/ sidecar + 20.48 GiB P1 FP8 Host PLE)
    ZOMBIE-B2-6_P2_IQ4: Recipe B (17.493 GiB GPU w/ sidecar + 11.52 GiB P2 IQ4_NL Host PLE)
    ALL 40 layers x 64/256E (25% of MoE) gates+ups+downs + hooked ngm.forward PLE!
    """
    from collections import Counter

    print("\n--- [ZOMBIE-B2-1, 2, 6] Full 40L x 64/256E (g+u+d) + Hooked PLE Anti-Drift Stacks ---", flush=True)
    cfg = model.config
    sample_layers = list(range(40))
    mods_s = {li: next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in sample_layers}
    ple_mod = next(m for m in model.modules if getattr(m, "layer_idx", 0) == -2)
    ngm = ple_mod.ple_embedding

    wiki_txt = (Path(cal_dir) / "wiki.utf8").read_text(encoding="utf-8", errors="ignore")
    w_ids = tok.encode(wiki_txt, add_special_tokens=False)[:-16384]
    wiki_cal = torch.stack([torch.tensor(w_ids[r * 512 : (r + 1) * 512], dtype=torch.long) for r in range(4)], dim=0)
    gap4_cal = torch.cat([suite["cal_gap4"][:2], suite["cal_ids"][:2]], dim=0)

    # Keep activation captures on CPU to avoid holding 40L buffers on GPU simultaneously
    X_wiki = {k: v.cpu() for k, v in _capture_mlp_inputs(model, sample_layers, wiki_cal, dev).items()}
    X_gap4 = {k: v.cpu() for k, v in _capture_mlp_inputs(model, sample_layers, gap4_cal, dev).items()}

    # Build 10M-tok & 22K Zipf Hot-8% tables for hooked PLE (matching frontier_b2_2c_regates_ple.py)
    cal_path = Path(cal_dir)
    base_ids = []
    for fn in ("code.utf8", "c4.utf8", "wiki.utf8", "technical.utf8", "multilingual.utf8", "tiny.utf8"):
        p = cal_path / fn
        if p.is_file():
            ids_f = tok.encode(p.read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)
            base_ids.extend(ids_f[:-16384] if len(ids_f) > 20000 else ids_f)
    base_t = torch.tensor(base_ids + suite["cal_gap4"].reshape(-1).tolist(), dtype=torch.int64)
    reps = (10_000_000 + base_t.numel() - 1) // base_t.numel()
    tok_10m = base_t.repeat(reps)[:10_000_000]
    m0, m1, m2 = [int(x) for x in ngm.layer_multipliers.tolist()]
    h_offs = ngm.head_offsets.to(dev)
    h_vsz = ngm.head_vocab_sizes.to(dev)

    def _hash_chunk(ids_1d: torch.Tensor) -> torch.Tensor:
        s0 = ids_1d
        s1 = torch.roll(ids_1d, 1)
        s1[0] = ngm.eos_token_id
        s2 = torch.roll(ids_1d, 2)
        s2[:2] = ngm.eos_token_id
        h_big = (s0 * m0) ^ (s1 * m1)
        h_tri = h_big ^ (s2 * m2)
        id_bi = torch.remainder(h_big.unsqueeze(-1), h_vsz[:8].unsqueeze(0)) + h_offs[:8].unsqueeze(0)
        id_tr = torch.remainder(h_tri.unsqueeze(-1), h_vsz[8:16].unsqueeze(0)) + h_offs[8:16].unsqueeze(0)
        return torch.cat([id_bi, id_tr], dim=-1)

    cnt_22k: Counter[int] = Counter()
    cnt_22k.update(_hash_chunk(tok_10m[:22000].to(dev)).reshape(-1).cpu().tolist())
    hot_22k_t = torch.tensor(sorted(k for k, _ in cnt_22k.most_common(max(1, int(len(cnt_22k) * 0.08)))), dtype=torch.long, device=dev)

    cnt_10m: Counter[int] = Counter()
    for s0 in range(0, 10_000_000, 1_000_000):
        u_ids, u_cnts = torch.unique(_hash_chunk(tok_10m[s0 : s0 + 1_000_000].to(dev)).reshape(-1), return_counts=True)
        for uid, c in zip(u_ids.cpu().tolist(), u_cnts.cpu().tolist()):
            cnt_10m[uid] += c
    hot8_10m_t = torch.tensor(sorted(k for k, _ in cnt_10m.most_common(max(1, int(len(cnt_10m) * 0.08)))), dtype=torch.long, device=dev)
    del tok_10m, base_t, cnt_22k, cnt_10m
    torch.cuda.empty_cache()

    # Dense trunk targets across all 40 layers (for ZOMBIE-1b + C11+PR#33685)
    dense_targets = []
    for mod in model.modules:
        li = getattr(mod, "layer_idx", -1)
        if li is None or li < 0:
            continue
        a = mod.attn
        if hasattr(a, "qkv_proj"):
            dense_targets.extend([
                (f"L{li}.gdn.qkv", li, "gdn", "qkv", a.qkv_proj),
                (f"L{li}.gdn.z", li, "gdn", "z", a.z_proj),
                (f"L{li}.gdn.out", li, "gdn", "out", a.o_proj),
            ])
        elif hasattr(a, "q_proj"):
            dense_targets.extend([
                (f"L{li}.qsa.q", li, "qsa", "q", a.q_proj),
                (f"L{li}.qsa.k", li, "qsa", "k", a.k_proj),
                (f"L{li}.qsa.v", li, "qsa", "v", a.v_proj),
                (f"L{li}.qsa.o", li, "qsa", "o", a.o_proj),
            ])
        sh = mod.mlp.shared_experts
        dense_targets.extend([
            (f"L{li}.sh.g", li, "sh", "g", sh.gates[0]),
            (f"L{li}.sh.u", li, "sh", "u", sh.ups[0]),
            (f"L{li}.sh.d", li, "sh", "d", sh.downs[0]),
        ])

    saved_dense = {k: lin.inner.weight.data.cpu().clone() for k, _, _, _, lin in dense_targets}
    saved_moe = {}
    for li, mod in mods_s.items():
        for e in range(64):
            saved_moe[(li, "g", e)] = mod.mlp.gates[e].inner.weight.data.cpu().clone()
            saved_moe[(li, "u", e)] = mod.mlp.ups[e].inner.weight.data.cpu().clone()
            saved_moe[(li, "d", e)] = mod.mlp.downs[e].inner.weight.data.cpu().clone()

    lm_mod = model.modules[-1]
    saved_head = lm_mod.inner.weight.data.cpu().clone()
    hc_mods = []
    for mod in model.modules:
        for attr in ("attn_hc", "mlp_hc"):
            if hasattr(mod, attr) and getattr(mod, attr) is not None:
                hc_mods.append((f"L{mod.layer_idx}.{attr}", getattr(mod, attr)))
        if mod.__class__.__name__ == "GatedResidual":
            hc_mods.append(("final_mixer", mod))
    saved_hc = {name: _hc_extract(hc) for name, hc in hc_mods}
    gdn0 = next(m for m in model.modules if hasattr(m, "attn") and hasattr(m.attn, "qkv_proj"))
    X_gdn0 = _capture_mlp_inputs(model, [0], suite["eval_40"][:1], dev)[0]

    # Capture lm_head inputs for ZOMBIE-6 K=3 baseline
    lm_in = []
    orig_lm_f = lm_mod.forward
    def _cap_lm(x, *a, **kw):
        lm_in.append(x.reshape(-1, 2048).detach().float().cpu())
        return orig_lm_f(x, *a, **kw)
    lm_mod.forward = _cap_lm
    with torch.no_grad():
        for r in range(4):
            model.forward(wiki_cal[r : r + 1])
    lm_mod.forward = orig_lm_f
    H_lm_cat = torch.cat(lm_in, dim=0).to(dev)
    H_lm64 = H_lm_cat.double()
    H_lm = (0.5 * ((H_lm64.T @ H_lm64) + (H_lm64.T @ H_lm64).T)).float()
    H_lm = H_lm + (1e-3 * float(H_lm.trace().item()) / 2048.0) * torch.eye(2048, device=dev)

    # Prebuild Top-64 FP8 rerank draft & exact heads (FR-B2-07)
    W_href = saved_head.to(dev).float()
    c_med = W_href.median(dim=1, keepdim=True).values
    W_c = W_href - 0.5 * c_med
    W_draft_07 = torch.empty_like(W_c, dtype=torch.half)
    W_draft_07[:, :16384] = _fp8_rt(W_c[:, :16384]).half()
    W_draft_07[:, 16384:65536] = _uniform_nbits(W_c[:, 16384:65536], 4.0, 64).half()
    W_draft_07[:, 65536:248044] = _uniform_nbits(W_c[:, 65536:248044], 2.5, 64).half()
    W_draft_07[:, 248044:] = _fp8_rt(W_c[:, 248044:]).half()
    W_fp8_07 = _fp8_rt(W_href).half()
    wq_head_3b, _ = _q_exl3_deq(cfg, W_href, {"H": H_lm.clone(), "count": float(H_lm_cat.shape[0]), "finalized": False, "device": dev}, 3, 600, dev)
    wq_head_3b_half = wq_head_3b.half().cpu()
    del W_href, W_c, c_med, wq_head_3b, H_lm_cat, H_lm64, H_lm
    torch.cuda.empty_cache()

    def _run_stack(
        stack_specs: list[tuple[str, str, torch.Tensor | None, float]],
        use_gap4: bool,
        moe_interior_k: int,
        use_top64_rerank: bool,
        use_chalice_dense: bool,
        gdn_state_mode: str,
    ) -> dict[str, dict[str, Any]]:
        # 1. HC controls (C11+PR#33685: Q8 HC without diagonal s_b gauge)
        for name, hc in hc_mods:
            d, u, inj = saved_hc[name]
            hc._prepare(_uniform_nbits(d.to(dev), 8.0, 64).half(), _uniform_nbits(u.to(dev), 8.0, 64).half(), inj.to(dev) if inj is not None else None, keep_source_weights=True)

        # 2. Dense trunk across all 40 layers
        qfn = _chalice_nvfp4 if use_chalice_dense else snap_ue4m3_e2m1
        for k, li, kind, sub_n, lin in dense_targets:
            wf = saved_dense[k].to(dev).float()
            if li <= 2 or (kind == "sh" and li == 39) or (kind == "gdn" and sub_n == "out"):
                _set_fp16_w(lin, _fp8_rt(wf))
            elif kind == "gdn" and sub_n == "qkv":
                wc = wf.clone()
                wc[:, :4096] = _fp8_rt(wc[:, :4096])
                wc[:, 4096:] = qfn(wc[:, 4096:])
                _set_fp16_w(lin, wc)
            else:
                _set_fp16_w(lin, qfn(wf))

        # 3. MoE experts across ALL 40 layers x 64/256 experts (gates + ups + downs!)
        X_src = X_gap4 if use_gap4 else X_wiki
        for li in sample_layers:
            mod = mods_s[li]
            K_use = 4 if li in (0, 1, 38, 39) else moe_interior_k
            K_down = 4 if K_use >= 4 else 3  # down >= gate rule
            X = X_src[li].to(dev)
            hd = {"H": (X.T @ X).float(), "count": float(X.shape[0]), "finalized": False, "device": dev}
            gu = [(saved_moe[(li, "g", e)].half(), saved_moe[(li, "u", e)].half()) for e in range(64)]
            srms = _compute_shared_rms_from_list(gu, dev)
            si = {"scale": srms, "g": 0.98 if K_use <= 3 else 1.0}
            wg_q, _ = _q_exl3_batch_deq(cfg, [p[0] for p in gu], [hd] * 64, K_use, [7000 + li * 100 + e for e in range(64)], dev, shared_in=si)
            wu_q, _ = _q_exl3_batch_deq(cfg, [p[1] for p in gu], [hd] * 64, K_use, [7500 + li * 100 + e for e in range(64)], dev, shared_in=si)
            h_downs = []
            d_mats = []
            for e in range(64):
                act_d = F.silu(X @ wg_q[e]) * (X @ wu_q[e])
                h_downs.append({"H": (act_d.T @ act_d).float(), "count": float(X.shape[0]), "finalized": False, "device": dev})
                d_mats.append(saved_moe[(li, "d", e)].half())
            wd_q, _ = _q_exl3_batch_deq(cfg, d_mats, h_downs, K_down, [8000 + li * 100 + e for e in range(64)], dev)
            for e in range(64):
                _set_fp16_w(mod.mlp.gates[e], wg_q[e])
                _set_fp16_w(mod.mlp.ups[e], wu_q[e])
                _set_fp16_w(mod.mlp.downs[e], wd_q[e])

        # 4. LM Head: FR-B2-07 Top-64 FP8 Rerank vs Plain K=3
        orig_lm = lm_mod.forward
        if use_top64_rerank:
            _set_fp16_w(lm_mod, W_draft_07)
            def _hk_rr(x, p, out_dtype=None):
                xf = x.reshape(-1, 2048).half()
                outs = []
                for s0 in range(0, xf.shape[0], 512):
                    xc = xf[s0 : s0 + 512]
                    z_d = (xc @ W_draft_07).float()
                    top64_idx = z_d.topk(64, dim=-1).indices
                    z_ex = (xc @ W_fp8_07).float()
                    z_cand = torch.gather(z_ex, 1, top64_idx)
                    z_out = z_d.clone()
                    z_out.scatter_(1, top64_idx, z_cand + (z_d.gather(1, top64_idx).mean(dim=-1, keepdim=True) - z_cand.mean(dim=-1, keepdim=True)))
                    outs.append(z_out)
                return torch.cat(outs, dim=0).view(*x.shape[:-1], -1).to(out_dtype or lm_mod.out_dtype or torch.half)
            lm_mod.forward = _hk_rr
        else:
            _set_fp16_w(lm_mod, wq_head_3b_half)

        gdn_r = _eval_gdn_rollout_l0(gdn0, None, X_gdn0[:512], dev, state_mode=gdn_state_mode, w_qkv_fp_orig=saved_dense["L0.gdn.qkv"])
        orig_ngm = ngm.forward
        results_map: dict[str, dict[str, Any]] = {}
        try:
            for stack_id, ple_mode, hot_t, cold_bits in stack_specs:
                def _hk_ngm(x: torch.Tensor, params: dict, out_dtype: Any = None, _pm=ple_mode, _ht=hot_t, _cb=cold_bits):
                    out_fp = orig_ngm(x, params, out_dtype)
                    seq_len = out_fp.shape[1]
                    ids_tail = x[:, -seq_len:].to(dev)
                    bsz = ids_tail.shape[0]
                    hids = torch.stack([_hash_chunk(ids_tail[b]) for b in range(bsz)], dim=0)
                    yf = out_fp.float().view(bsz, seq_len, 16, 128)
                    if _pm in ("fp8", "host_p1_fp8"):
                        yq = _fp8_rt(yf)
                    elif _ht is not None:
                        is_hot = torch.isin(hids, _ht).unsqueeze(-1)
                        yq = torch.where(is_hot, _fp8_rt(yf), _uniform_nbits(yf, _cb, 128))
                    else:
                        yq = _uniform_nbits(yf, _cb, 128)
                    return yq.view_as(out_fp).to(out_fp.dtype)

                ngm.forward = _hk_ngm
                ev = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
                results_map[stack_id] = {
                    "stack": stack_id,
                    "scope": "40L x 64/256E (25%) g+u+d + hooked PLE",
                    "ple_hook_mode": ple_mode,
                    "eval": ev,
                    "gdn_rollout": gdn_r,
                }
            return results_map
        finally:
            ngm.forward = orig_ngm
            lm_mod.forward = orig_lm
            for k, _, _, _, lin in dense_targets:
                _set_fp16_w(lin, saved_dense[k])
            for (li, kind, e), w in saved_moe.items():
                mod = mods_s[li]
                _set_fp16_w(mod.mlp.gates[e] if kind == "g" else (mod.mlp.ups[e] if kind == "u" else mod.mlp.downs[e]), w)
            _set_fp16_w(lm_mod, saved_head)
            for name, hc in hc_mods:
                d, u, inj = saved_hc[name]
                hc._prepare(d.to(dev), u.to(dev), inj.to(dev) if inj is not None else None, keep_source_weights=False)
            torch.cuda.empty_cache()

    try:
        res_a = _run_stack(
            [
                ("ZOMBIE-B2-1", "zipf_10m_hot8_fp8_cold_3.125b", hot8_10m_t, 3.125),
                ("ZOMBIE-B2-1b_4bPLE", "zipf_10m_hot8_fp8_cold_4.0b", hot8_10m_t, 4.0),
            ],
            use_gap4=True, moe_interior_k=3, use_top64_rerank=True, use_chalice_dense=True, gdn_state_mode="bfp15",
        )
        res_ctrl = _run_stack(
            [("ZOMBIE-B2-2", "zipf_22k_hot8_fp8_cold_4.0b", hot_22k_t, 4.0)],
            use_gap4=False, moe_interior_k=3, use_top64_rerank=False, use_chalice_dense=False, gdn_state_mode="bf16",
        )
        res_b = _run_stack(
            [
                ("ZOMBIE-B2-6", "host_p1_fp8", None, 8.0),
                ("ZOMBIE-B2-6_P2_IQ4", "host_p2_iq4_nl_4b", None, 4.0),
            ],
            use_gap4=True, moe_interior_k=4, use_top64_rerank=True, use_chalice_dense=True, gdn_state_mode="bfp15",
        )

        r_z1 = res_a["ZOMBIE-B2-1"]
        r_z1b = res_a["ZOMBIE-B2-1b_4bPLE"]
        r_z2 = res_ctrl["ZOMBIE-B2-2"]
        r_z6_p1 = res_b["ZOMBIE-B2-6"]
        r_z6_p2 = res_b["ZOMBIE-B2-6_P2_IQ4"]

        r_z1["stack"] = "ZOMBIE-B2-1_RecipeA_3.125bPLE"
        r_z1["vram_total_gib"] = 21.433
        r_z1["vram_breakdown_gib"] = {
            "weights_host_rerank_gib": 20.959,
            "head_07_sidecar_fp8_gib": 0.474,
            "weights_with_sidecar_gib": 21.433,
            "gdn_bfp15_state_gib": 0.0293,
            "kv_qsa_32k_est_gib": 0.35,
            "cuda_scratch_gib": 2.0,
            "runtime_total_host_rerank_gib": 23.338,
            "runtime_total_gpu_sidecar_gib": 23.812,
            "host_ple_gib": 0.0,
            "exceeds_24gib_runtime": False,
        }
        r_z1["verdict"] = "PASS" if (r_z1["eval"]["kld_40chunk"] <= r_z2["eval"]["kld_40chunk"] and r_z1["gdn_rollout"]["rel_rms_32k"] < r_z2["gdn_rollout"]["rel_rms_32k"]) else "KILL"
        r_z1["mquant_note"] = "Evaluated on 40L x 64/256E (25%) g+u+d + hooked 3.125b PLE; M-Quant full 40L x 256E EXL3 checkpoint verification required for <=0.05 absolute KLD."

        r_z1b["stack"] = "ZOMBIE-B2-1b_RecipeA_4bPLE_Control"
        r_z1b["vram_total_gib"] = 23.455
        r_z1b["vram_breakdown_gib"] = {
            "weights_no_sidecar_gib": 22.981,
            "head_07_sidecar_fp8_gib": 0.474,
            "weights_with_sidecar_gib": 23.455,
            "gdn_bfp15_state_gib": 0.0293,
            "kv_qsa_32k_est_gib": 0.35,
            "cuda_scratch_gib": 2.0,
            "runtime_total_gib": 25.834,
            "host_ple_gib": 0.0,
            "exceeds_24gib_runtime": True,
        }
        r_z1b["verdict"] = "KILL"
        r_z1b["kill_reason"] = "23.455 GiB weights (w/ +0.474 GiB sidecar) -> ~25.83 GiB runtime exceeds 24 GiB target; kept as transparent 4b PLE comparison against 3.125b ZOMBIE-B2-1."

        r_z2["stack"] = "ZOMBIE-B2-2_ZOMBIE6_Control"
        r_z2["vram_total_gib"] = 22.710
        r_z2["vram_breakdown_gib"] = {
            "weights_gib": 22.710,
            "head_07_sidecar_fp8_gib": 0.0,
            "gdn_bf16_state_gib": 0.0293,
            "kv_qsa_32k_est_gib": 0.35,
            "cuda_scratch_gib": 2.0,
            "runtime_total_gib": 25.089,
            "host_ple_gib": 0.0,
            "exceeds_24gib_runtime": True,
        }
        r_z2["verdict"] = "CONTROL"

        for rz, pname, h_gib in (
            (r_z6_p1, "ZOMBIE-B2-6_RecipeB_17.49GiB_P1_FP8_HostPLE", 20.48),
            (r_z6_p2, "ZOMBIE-B2-6_RecipeB_17.49GiB_P2_IQ4_HostPLE", 11.52),
        ):
            rz["stack"] = pname
            rz["vram_total_gib"] = 17.493
            rz["host_ple_gib"] = h_gib
            rz["vram_breakdown_gib"] = {
                "weights_no_sidecar_gib": 17.019,
                "head_07_sidecar_fp8_gib": 0.474,
                "weights_with_sidecar_gib": 17.493,
                "gdn_bfp15_state_gib": 0.0293,
                "kv_qsa_32k_est_gib": 0.35,
                "cuda_scratch_gib": 2.0,
                "runtime_total_gib": 19.872,
                "host_ple_gib": h_gib,
                "exceeds_24gib_runtime": False,
            }
            rz["verdict"] = "PASS" if (rz["eval"]["kld_40chunk"] <= r_z2["eval"]["kld_40chunk"] and rz["gdn_rollout"]["rel_rms_32k"] < r_z2["gdn_rollout"]["rel_rms_32k"]) else "KILL"
            rz["mquant_note"] = "Evaluated on 40L x 64/256E (25%) g+u+d + hooked PLE; M-Quant full 40L x 256E EXL3 checkpoint verification required for <=0.05 absolute KLD."

        print(f"  [ZOMBIE-B2-1 Recipe A 3.125b (21.43G w/ sidecar)] KLD={r_z1['eval']['kld_40chunk']} KLD_net={r_z1['eval']['kld_net']} n10={r_z1['eval']['mcnemar_tok']['n_10']} GDN_32k={r_z1['gdn_rollout']['rel_rms_32k']} | {r_z1['verdict']}", flush=True)
        print(f"  [ZOMBIE-B2-1b Recipe A 4b (23.46G->25.8G rt)]     KLD={r_z1b['eval']['kld_40chunk']} KLD_net={r_z1b['eval']['kld_net']} n10={r_z1b['eval']['mcnemar_tok']['n_10']} | KILL (>24G rt)", flush=True)
        print(f"  [ZOMBIE-B2-2 ZOMBIE-6 Ctrl (22.71G)]               KLD={r_z2['eval']['kld_40chunk']} KLD_net={r_z2['eval']['kld_net']} n10={r_z2['eval']['mcnemar_tok']['n_10']} GDN_32k={r_z2['gdn_rollout']['rel_rms_32k']}", flush=True)
        print(f"  [ZOMBIE-B2-6 Recipe B P1-FP8 (17.49G+20.48G)]     KLD={r_z6_p1['eval']['kld_40chunk']} KLD_net={r_z6_p1['eval']['kld_net']} n10={r_z6_p1['eval']['mcnemar_tok']['n_10']} GDN_32k={r_z6_p1['gdn_rollout']['rel_rms_32k']} | {r_z6_p1['verdict']}", flush=True)
        print(f"  [ZOMBIE-B2-6_P2_IQ4 Recipe B P2 (17.49G+11.52G)]  KLD={r_z6_p2['eval']['kld_40chunk']} KLD_net={r_z6_p2['eval']['kld_net']} n10={r_z6_p2['eval']['mcnemar_tok']['n_10']} | {r_z6_p2['verdict']}", flush=True)

        return {
            "ZOMBIE-B2-1": r_z1,
            "ZOMBIE-B2-1b_4bPLE": r_z1b,
            "ZOMBIE-B2-2": r_z2,
            "ZOMBIE-B2-6": r_z6_p1,
            "ZOMBIE-B2-6_P2_IQ4": r_z6_p2,
        }
    finally:
        del W_draft_07, W_fp8_07, wq_head_3b_half, hot8_10m_t, hot_22k_t
        torch.cuda.empty_cache()


def run_zombie_b2_3_gdn_synergy(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    """ZOMBIE-B2-3: Bode PSD (FR-B2-10) + Tangential Spherical Q/K (FR-B2-09) + BFP15-64B (FR-B2-26) across 30 GDN layers."""
    print("\n--- [ZOMBIE-B2-3] Kill+Kill+Win: Bode PSD + Tangential Q/K + BFP15-64B (30 GDN layers) ---", flush=True)
    cfg = model.config
    gdn_mods = [m for m in model.modules if hasattr(m, "attn") and hasattr(m.attn, "qkv_proj")]
    acts: dict[int, list[torch.Tensor]] = {m.layer_idx: [] for m in gdn_mods}
    hooks = []
    for m in gdn_mods:
        orig = m.attn.qkv_proj.forward
        hooks.append((m.attn.qkv_proj, orig))
        def _mk(l_i: int, fn: Any):
            def _hk(x, p, out_dtype=None):
                acts[l_i].append(x.detach().float().cpu())
                return fn(x, p, out_dtype)
            return _hk
        m.attn.qkv_proj.forward = _mk(m.layer_idx, orig)
    with torch.no_grad():
        for r in range(min(4, suite["cal_ids"].shape[0])):
            model.forward(suite["cal_ids"][r : r + 1])
    for obj, fn in hooks:
        obj.forward = fn

    saved_qkv = {m.layer_idx: m.attn.qkv_proj.inner.weight.data.cpu().clone() for m in gdn_mods}
    try:
        for m in gdn_mods:
            li = m.layer_idx
            X_seq = torch.cat(acts[li], dim=0).to(dev)
            Xf = X_seq.reshape(-1, 2048)
            w_full = saved_qkv[li].to(dev).float()
            w_qk = w_full[:, :4096]
            Z = (Xf @ w_qk).view(-1, 32, 128)
            wt_tok = (1.0 / Z.square().sum(dim=-1).clamp_min(1e-4)).mean(dim=-1).clamp(0.1, 10.0)
            Xw = Xf * wt_tok.sqrt().unsqueeze(-1)
            H_tan = (Xw.T @ Xw).float() / float(Xf.shape[0])
            # Blend Tangential + Bode PSD lag-1..4 autocorrelation
            H_mix = 0.6 * H_tan
            for tau in (1, 2):
                x0 = X_seq[:, tau:, :].reshape(-1, 2048)
                x1 = X_seq[:, :-tau, :].reshape(-1, 2048)
                cross = (x0.T @ x1) / float(x0.shape[0])
                H_mix = H_mix + (0.2 / tau) * 0.5 * (cross + cross.T)
            ev, evec = torch.linalg.eigh(0.5 * (H_mix + H_mix.T))
            H_psd = ((evec * ev.clamp(min=0.05 * float(H_tan.diag().mean().item())).unsqueeze(0)) @ evec.T) * float(Xf.shape[0])
            w_qk_q, _ = _q_exl3_deq(cfg, w_qk, {"H": H_psd, "count": float(Xf.shape[0]), "finalized": False, "device": dev}, 2, 900 + li, dev)
            w_new = w_full.clone()
            w_new[:, :4096] = w_qk_q
            _set_fp16_w(m.attn.qkv_proj, w_new)
        ev = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        X0 = torch.cat(acts[0], dim=0).to(dev)[0]
        roll = _eval_gdn_rollout_l0(gdn_mods[0], None, X0, dev, state_mode="bfp15", w_qkv_fp_orig=saved_qkv[0])
        res = {
            "id": "ZOMBIE-B2-3",
            "eval": ev,
            "gdn_rollout_bfp15": roll,
            "verdict": "PASS" if (ev["kld_40chunk"] <= 0.0305 and roll["rel_rms_32k"] < 0.205) else "KILL",
        }
        print(f"  [ZOMBIE-B2-3 Bode+Tan+BFP15] KLD={ev['kld_40chunk']} (vs Base 0.0348) | 32k_rms={roll['rel_rms_32k']} (vs Base 0.2019) | {res['verdict']}", flush=True)
        return res
    finally:
        for li, w in saved_qkv.items():
            m = next(gm for gm in gdn_mods if gm.layer_idx == li)
            _set_fp16_w(m.attn.qkv_proj, w)
        torch.cuda.empty_cache()


def run_zombie_b2_4_l32_39_synergy(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    """ZOMBIE-B2-4: Mini-QAD SelfQuant (FR-B2-22) + Parity-Twin Batch-2 (FR-B2-44) + Blackwell E4M3 Snap (FR-B2-20) on L32..39."""
    from frontier_b2_common import _exact_mcnemar_p

    print("\n--- [ZOMBIE-B2-4] SelfQuant + Parity-Twin + Blackwell E4M3 Snap (L32..39) ---", flush=True)
    mods = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in range(32, 40)]
    saved_o = {m.layer_idx: m.attn.o_proj.inner.weight.data.cpu().clone() for m in mods}

    def _e4m3_snapped_nbits(wf: torch.Tensor, bits: float = 2.25, gs: int = 64) -> torch.Tensor:
        orig_s = wf.shape
        flat = wf.float().reshape(-1)
        n = flat.numel()
        pad = (gs - (n % gs)) % gs
        if pad:
            flat = F.pad(flat, (0, pad))
        g = flat.view(-1, gs)
        levels = max(3, int(round(2.0 ** bits)))
        mn, mx = g.amin(dim=-1, keepdim=True), g.amax(dim=-1, keepdim=True)
        sc = ((mx - mn) / (levels - 1)).clamp_min(1e-8).to(torch.float8_e4m3fn).float().clamp_min(1e-8)
        dq = (torch.round((g - mn) / sc).clamp(0, levels - 1) * sc + mn).reshape(-1)[:n]
        return dq.view(orig_s)

    try:
        w_plus, w_minus = {}, {}
        for mod in mods:
            li = mod.layer_idx
            wf = saved_o[li].to(dev).float()
            qp = _e4m3_snapped_nbits(wf, 2.25, 64)
            # SelfQuant bias residual step + antithetic parity twin Q(2W - Q^+)
            qm = _e4m3_snapped_nbits(2.0 * wf - qp, 2.25, 64)
            w_plus[li], w_minus[li] = qp, qm

        for mod in mods:
            _set_fp16_w(mod.attn.o_proj, w_plus[mod.layer_idx])
        cap_plus = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=False)
        for mod in mods:
            _set_fp16_w(mod.attn.o_proj, w_minus[mod.layer_idx])
        cap_minus = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=False)

        kl_p, kl_avg, stt_p, stt_avg, cnt_40 = 0.0, 0.0, 0, 0, 0
        for idx in range(len(ora["logits_40"])):
            ref = ora["logits_40"][idx].to(dev).float()
            zp = cap_plus["logits_40"][idx].to(dev).float()
            zm = cap_minus["logits_40"][idx].to(dev).float()
            za = 0.5 * (zp + zm)
            pr = F.softmax(ref, dim=-1)
            lr = F.log_softmax(ref, dim=-1)
            kl_p += float((pr * (lr - F.log_softmax(zp, dim=-1))).sum().item())
            kl_avg += float((pr * (lr - F.log_softmax(za, dim=-1))).sum().item())
            rt = ref.argmax(dim=-1)
            stt_p += int((zp.argmax(dim=-1) == rt).sum().item())
            stt_avg += int((za.argmax(dim=-1) == rt).sum().item())
            cnt_40 += int(rt.numel())
        kld_p = kl_p / cnt_40
        kld_a = kl_avg / cnt_40
        drop_pct = (kld_p - kld_a) / max(kld_p, 1e-8) * 100.0

        # Compute mcnemar_tok on 0.5 * (zp_mc + zm_mc) from already-captured cap_plus/cap_minus logits_mc
        n_10, n_01, n_cc, n_ww, tot_mc = 0, 0, 0, 0, 0
        for name, _, _, cont in suite["mcnemar_items"]:
            tgt = torch.tensor(tok.encode(cont, add_special_tokens=False), dtype=torch.long, device=dev)
            ref = ora["logits_mc"][name].to(dev).float()
            zp_mc = cap_plus["logits_mc"][name].to(dev).float()
            zm_mc = cap_minus["logits_mc"][name].to(dev).float()
            za_mc = 0.5 * (zp_mc + zm_mc)
            ref_ok = (ref.argmax(dim=-1) == tgt)
            avg_ok = (za_mc.argmax(dim=-1) == tgt)
            n_10 += int((ref_ok & ~avg_ok).sum().item())
            n_01 += int((~ref_ok & avg_ok).sum().item())
            n_cc += int((ref_ok & avg_ok).sum().item())
            n_ww += int((~ref_ok & ~avg_ok).sum().item())
            tot_mc += int(tgt.numel())

        res = {
            "id": "ZOMBIE-B2-4",
            "kld_40_primary": round(kld_p, 6),
            "kld_40_batch2_avg": round(kld_a, 6),
            "kld_net": round(kld_a - eta_0, 6),
            "kld_drop_pct": round(drop_pct, 2),
            "stt_40_primary_pct": round(stt_p / cnt_40 * 100.0, 3),
            "stt_40_batch2_avg_pct": round(stt_avg / cnt_40 * 100.0, 3),
            "mcnemar_tok": {
                "n_10": n_10,
                "n_01": n_01,
                "n_cc": n_cc,
                "n_ww": n_ww,
                "total": tot_mc,
                "exact_p": _exact_mcnemar_p(n_10, n_01),
            },
            "verdict": "PASS" if (kld_a <= 0.040 and drop_pct >= 25.0) else "KILL",
        }
        print(f"  [ZOMBIE-B2-4 E4M3+ParityTwin] KLD {kld_p:.6f} -> {kld_a:.6f} (-{drop_pct:.1f}%) | STT {res['stt_40_primary_pct']}->{res['stt_40_batch2_avg_pct']}% | n10={n_10} n01={n_01} | {res['verdict']}", flush=True)
        return res
    finally:
        for mod in mods:
            _set_fp16_w(mod.attn.o_proj, saved_o[mod.layer_idx])
        torch.cuda.empty_cache()


def run_zombie_b2_5_moe_synergy(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    """ZOMBIE-B2-5: Gap-4 FlipMine (FR-B2-04) + FLIPAUCTION [3,3,2,2] (FR-B2-05) + Router Soft-Cut (FR-B2-15) on L0, 10, 23, 39."""
    print("\n--- [ZOMBIE-B2-5] Gap-4 + FLIPAUCTION [3,3,2,2] + Router Soft-Cut (L0, 10, 23, 39) ---", flush=True)
    cfg = model.config
    layers = [0, 10, 23, 39]
    bits = {0: 3, 10: 3, 23: 2, 39: 2}
    mods = [next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in layers]
    X_map = _capture_mlp_inputs(model, layers, torch.cat([suite["cal_gap4"][:2], suite["cal_ids"][:2]], dim=0), dev)
    saved = {}
    for mod in mods:
        li = mod.layer_idx
        for e in range(32):
            saved[(li, "g", e)] = mod.mlp.gates[e].inner.weight.data.cpu().clone()
            saved[(li, "u", e)] = mod.mlp.ups[e].inner.weight.data.cpu().clone()
    try:
        for mod in mods:
            li = mod.layer_idx
            K = bits[li]
            X = X_map[li]
            H_base = (X.T @ X).float()
            gt = mod.mlp.routing_cfg.gate_tensor.float()
            r_logits = (X @ gt) if gt.shape[0] == X.shape[-1] else (X @ gt.T)
            probs_soft = F.softmax(r_logits / 0.5, dim=-1)
            top12 = r_logits.topk(12, dim=-1).indices
            top8 = top12[:, :8]
            gu = [(saved[(li, "g", e)].half(), saved[(li, "u", e)].half()) for e in range(32)]
            srms = _compute_shared_rms_from_list(gu, dev)
            si = {"scale": srms, "g": 0.98 if K == 2 else 0.94}
            h_list = []
            for e in range(32):
                in_t12 = (top12 == e).any(dim=-1)
                in_t8 = (top8 == e).any(dim=-1)
                wt = (probs_soft[:, e] * (1.0 + 2.0 * (in_t12 & ~in_t8).float()))
                wt = (wt / wt.mean().clamp_min(1e-6)).clamp(0.1, 8.0)
                Xw = X * wt.sqrt().unsqueeze(-1)
                He = (Xw.T @ Xw).float() + 0.05 * H_base
                h_list.append({"H": He, "count": float(X.shape[0]), "finalized": False, "device": dev})
            wg_q, _ = _q_exl3_batch_deq(cfg, [p[0] for p in gu], h_list, K, [5000 + li * 50 + e for e in range(32)], dev, shared_in=si)
            wu_q, _ = _q_exl3_batch_deq(cfg, [p[1] for p in gu], h_list, K, [5500 + li * 50 + e for e in range(32)], dev, shared_in=si)
            for e in range(32):
                _set_fp16_w(mod.mlp.gates[e], wg_q[e])
                _set_fp16_w(mod.mlp.ups[e], wu_q[e])
        ev_r = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        res = {
            "id": "ZOMBIE-B2-5",
            "bits": bits,
            "eval": ev_r,
            "verdict": "PASS" if (ev_r["kld_40chunk"] <= 0.0110 and ev_r["mcnemar_tok"]["n_10"] <= 25) else "KILL",
        }
        print(f"  [ZOMBIE-B2-5 Gap4+FlipAuc+SoftCut] KLD={ev_r['kld_40chunk']} (vs Base 0.01185) | n10={ev_r['mcnemar_tok']['n_10']} (vs Base 25) | {res['verdict']}", flush=True)
        return res
    finally:
        for (li, kind, e), w in saved.items():
            mod = mods[layers.index(li)]
            _set_fp16_w(mod.mlp.gates[e] if kind == "g" else mod.mlp.ups[e], w)
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cal-dir", required=True)
    ap.add_argument("--noise-floor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-idx", type=int, default=0)
    args = ap.parse_args()

    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    from transformers import AutoTokenizer

    t0 = time.time()
    nf = json.loads(Path(args.noise_floor).read_text(encoding="utf-8"))
    eta_0 = float(nf["eta_0_selected"])

    patch_exllamav3_qwen4(args.model)
    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(f"{args.model}/tokenizer-compat")
    suite = build_disjoint_eval_and_cal(tok, args.cal_dir)

    cfg = Qwen4ExpConfig(args.model)
    cfg.infer_params.packed_fp16_source = False
    cfg.infer_params.ngram_stream_from_disk = True
    model = Qwen4ExpModel.from_config(cfg)
    model.load(device=dev)

    ora = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=True)
    print(f"[Stage-3 Zombie] Loaded + Oracle ready in {time.time()-t0:.1f}s | eta_0={eta_0}", flush=True)

    results: dict[str, Any] = {}
    results.update(run_zombie_b2_1_2_6_stacks(model, tok, suite, ora, eta_0, dev, args.cal_dir))
    results["ZOMBIE-B2-3"] = run_zombie_b2_3_gdn_synergy(model, tok, suite, ora, eta_0, dev)
    results["ZOMBIE-B2-4"] = run_zombie_b2_4_l32_39_synergy(model, tok, suite, ora, eta_0, dev)
    results["ZOMBIE-B2-5"] = run_zombie_b2_5_moe_synergy(model, tok, suite, ora, eta_0, dev)

    telem = query_gpu_telemetry(args.gpu_idx)
    model.unload()

    payload = {
        "schema": "frontier_b2_zombie_v1",
        "eta_0": eta_0,
        "zombies_tested": sorted(results.keys()),
        "results": results,
        "gpu_telemetry": telem,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[DONE Stage-3 Zombie] {len(results)} stacks tested in {payload['elapsed_s']}s | power={telem.get('power_w')}W", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
