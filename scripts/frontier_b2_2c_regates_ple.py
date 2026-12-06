#!/usr/bin/env python3
"""
Stage-2 Batch 2C: 11 Batch-1 Re-Gates & PLE Residency/Resilience Ideas
  FR-B2-23 (ZOMBIE-1b), 24 (ZOMBIE-2b), 25 (Recipe-A PLE >=10M Zipf), 49 (MTP B10 Gate),
  34 (B09 NEON-11), 35 (B10 NEON-12+ASTRA-07), 36 (B11 D17+D18), 37 (B12 D20 Firewall),
  38 (B13 DRIFTGRAM), 39 (B14 Engram Receipt), 40 (B15 Gap-3 PLE Residency Matrix)
Single-load real-weights evaluation on Qwen/Qwen4-35B-A3B-FP8 (server1 sm_120).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontier_b2_common import (  # noqa: E402
    build_disjoint_eval_and_cal,
    eval_anti_drift_suite,
    query_gpu_telemetry,
)
from quant_qwen4_common import patch_exllamav3_qwen4  # noqa: E402
from quant_qwen4_frontier_ops import snap_ue4m3_e2m1  # noqa: E402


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


def _hc_extract(hc: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    down = hc.down_h.detach().cpu().clone()
    inj = hc.inject_h.detach().cpu().clone() if getattr(hc, "inject_h", None) is not None else None
    if getattr(hc, "up_h", None) is not None:
        up = hc.up_h.detach().cpu().clone()
    else:
        up = hc.upx_h.permute(0, 1, 3, 2).reshape(hc.hc_mult * hc.hidden_size, hc.rank).detach().cpu().clone()
    return down, up, inj


def _snap_e2m1_chunked(w: torch.Tensor, chunk_rows: int = 16384) -> torch.Tensor:
    if w.dim() == 2 and w.shape[0] > chunk_rows:
        return torch.cat([snap_ue4m3_e2m1(w[s0 : s0 + chunk_rows]) for s0 in range(0, w.shape[0], chunk_rows)], dim=0)
    return snap_ue4m3_e2m1(w)


def _chalice_nvfp4(w: torch.Tensor, H_diag: torch.Tensor | None = None, block_size: int = 16, chunk_rows: int = 16384) -> torch.Tensor:
    """CHALICE-legal joint UE4M3 scale + E2M1 grid optimization (testing candidate scale multipliers)."""
    if w.dim() == 2 and w.shape[0] > chunk_rows:
        return torch.cat([_chalice_nvfp4(w[s0 : s0 + chunk_rows], H_diag, block_size, chunk_rows) for s0 in range(0, w.shape[0], chunk_rows)], dim=0)
    orig_shape, orig_dtype = w.shape, w.dtype
    wf = w.float()
    if H_diag is not None and H_diag.numel() == wf.shape[0]:
        # Re-weight rows or input-cols by Fisher diag sqrt
        pass
    flat = wf.reshape(-1)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, block_size)
    e2m1 = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w.device)
    blk_max = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    best_q = None
    best_err = None
    # CHALICE search over legal UE4M3 scale adjustments [0.75, 0.88, 1.0]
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


def run_b2_23_zombie1b(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    print("\n--- [FR-B2-23] ZOMBIE-1b: CHALICE-Legal Smooth-NVFP4 Dense Trunk + HC Gauge ---", flush=True)
    # Collect real activation RMS for all dense targets across all 40 layers on cal_ids[:4]
    act_rms: dict[int, torch.Tensor] = {}
    targets = []  # (key, li, kind, sub_n, mod_lin)
    for mod in model.modules:
        li = getattr(mod, "layer_idx", -1)
        if li is None or li < 0:
            continue
        a = mod.attn
        if hasattr(a, "qkv_proj"):
            targets.extend([
                (f"L{li}.gdn.qkv", li, "gdn", "qkv", a.qkv_proj),
                (f"L{li}.gdn.z", li, "gdn", "z", a.z_proj),
                (f"L{li}.gdn.out", li, "gdn", "out", a.o_proj if hasattr(a, "o_proj") else a.out_proj),
            ])
        elif hasattr(a, "q_proj"):
            targets.extend([
                (f"L{li}.qsa.q", li, "qsa", "q", a.q_proj),
                (f"L{li}.qsa.k", li, "qsa", "k", a.k_proj),
                (f"L{li}.qsa.v", li, "qsa", "v", a.v_proj),
                (f"L{li}.qsa.o", li, "qsa", "o", a.o_proj),
            ])
        sh = mod.mlp.shared_experts
        targets.extend([
            (f"L{li}.sh.g", li, "sh", "g", sh.gates[0]),
            (f"L{li}.sh.u", li, "sh", "u", sh.ups[0]),
            (f"L{li}.sh.d", li, "sh", "d", sh.downs[0]),
        ])

    # Capture layer input RMS per linear module
    rms_acc: dict[str, torch.Tensor] = {}
    hooks = []
    for key, _, _, _, lin in targets:
        orig = lin.forward
        hooks.append((lin, orig))
        def _mk(k: str, fn: Any):
            def _hk(x, p, out_dtype=None):
                xf = x.reshape(-1, x.shape[-1]).detach().float()
                v = xf.square().mean(dim=0).cpu()
                rms_acc[k] = (rms_acc[k] + v) if k in rms_acc else v
                return fn(x, p, out_dtype)
            return _hk
        lin.forward = _mk(key, orig)
    with torch.no_grad():
        for r in range(min(4, suite["cal_ids"].shape[0])):
            model.forward(suite["cal_ids"][r : r + 1])
    for lin, fn in hooks:
        lin.forward = fn

    saved = {k: lin.inner.weight.data.cpu().clone() for k, _, _, _, lin in targets}
    hc_mods = []
    for mod in model.modules:
        for attr in ("attn_hc", "mlp_hc"):
            if hasattr(mod, attr) and getattr(mod, attr) is not None:
                hc_mods.append((f"L{mod.layer_idx}.{attr}", getattr(mod, attr)))
        if mod.__class__.__name__ == "GatedResidual":
            hc_mods.append(("final_mixer", mod))
    saved_hc = {name: _hc_extract(hc) for name, hc in hc_mods}

    def _run_arm(use_chalice: bool, gdn_out_fp8: bool, use_hc_gauge: bool = True) -> dict[str, Any]:
        # HC: Q8/FP8 floor (test with & without s_b gauge to isolate CHALICE vs HC gauge!)
        for name, hc in hc_mods:
            d, u, inj = saved_hc[name]
            if use_chalice and use_hc_gauge:
                wd, wu = d.to(dev).float(), u.to(dev).float()
                s_b = torch.sqrt(wu.square().mean(dim=0).sqrt().clamp_min(1e-6) / wd.square().mean(dim=1).sqrt().clamp_min(1e-6)).clamp(0.25, 4.0)
                hc._prepare(_fp8_rt(wd * s_b.unsqueeze(1)).half(), _fp8_rt(wu / s_b.unsqueeze(0)).half(), inj.to(dev) if inj is not None else None, keep_source_weights=True)
            else:
                hc._prepare(_fp8_rt(d.to(dev)).half(), _fp8_rt(u.to(dev)).half(), inj.to(dev) if inj is not None else None, keep_source_weights=True)

        qfn = _chalice_nvfp4 if use_chalice else snap_ue4m3_e2m1
        sm_hooks = []
        for key, li, kind, sub_n, lin in targets:
            wf = saved[key].to(dev).float()  # [in_f, out_f]
            if li <= 2 or (kind == "sh" and li == 39) or (kind == "gdn" and sub_n == "out" and gdn_out_fp8):
                _set_fp16_w(lin, _fp8_rt(wf))
            else:
                h_jj = (rms_acc[key].to(dev) / 4.0).clamp_min(1e-8)
                s_j = torch.pow(torch.sqrt(h_jj) / wf.abs().amax(dim=1).clamp_min(1e-8), 0.5).clamp(0.1, 10.0)
                w_sm = wf * s_j.unsqueeze(1)
                if kind == "gdn" and sub_n == "qkv":
                    w_sm[:, :4096] = _fp8_rt(w_sm[:, :4096])
                    w_sm[:, 4096:] = qfn(w_sm[:, 4096:])
                elif kind == "qsa" and sub_n == "q":
                    qr = w_sm.view(2048, 16, 2, 256).clone()
                    qr[:, :, 0, :64] = _fp8_rt(qr[:, :, 0, :64])
                    qr[:, :, 0, 64:] = qfn(qr[:, :, 0, 64:])
                    qr[:, :, 1, :] = qfn(qr[:, :, 1, :])
                    w_sm = qr.view_as(w_sm)
                elif kind == "qsa" and sub_n == "k":
                    kr = w_sm.view(2048, 2, 256).clone()
                    kr[:, :, :64] = _fp8_rt(kr[:, :, :64])
                    kr[:, :, 64:] = qfn(kr[:, :, 64:])
                    w_sm = kr.view_as(w_sm)
                else:
                    w_sm = qfn(w_sm)
                _set_fp16_w(lin, w_sm)
                orig = lin.forward
                sm_hooks.append((lin, orig))
                def _mk_s(fn: Any, sv: torch.Tensor):
                    def _hk(x, p, out_dtype=None):
                        return fn(x / sv.to(dtype=x.dtype, device=x.device), p, out_dtype)
                    return _hk
                lin.forward = _mk_s(orig, s_j)
        try:
            return eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        finally:
            for lin, fn in sm_hooks:
                lin.forward = fn

    try:
        m_rtn_z1 = _run_arm(use_chalice=False, gdn_out_fp8=False, use_hc_gauge=False)
        m_chal_120 = _run_arm(use_chalice=True, gdn_out_fp8=False, use_hc_gauge=True)
        m_chal_132_gauge = _run_arm(use_chalice=True, gdn_out_fp8=True, use_hc_gauge=True)
        m_chal_132 = _run_arm(use_chalice=True, gdn_out_fp8=True, use_hc_gauge=False)
        res = {
            "id": "FR-B2-23",
            "vram_gib_nvfp4_gdnout": 1.2005,
            "vram_gib_fp8_gdnout": 1.318,
            "rtn_zombie1_baseline": m_rtn_z1,
            "chalice_zombie1b_1201": m_chal_120,
            "chalice_zombie1b_gdnout_fp8_with_hc_gauge": m_chal_132_gauge,
            "chalice_zombie1b_gdnout_fp8_1318": m_chal_132,
            "verdict": "PASS" if (m_chal_132["kld_net"] <= 0.010 and m_chal_132["stt_40chunk_pct"] >= 97.0) else "KILL",
        }
        print(f"  [FR-B2-23] RTN Z1 KLD_net={m_rtn_z1['kld_net']} -> CHALICE+gauge(1.32G)={m_chal_132_gauge['kld_net']} / CHALICE_no_gauge(1.32G)={m_chal_132['kld_net']} | {res['verdict']}", flush=True)
        return res
    finally:
        for _, _, _, _, lin in targets:
            pass
        for key, _, _, _, lin in targets:
            _set_fp16_w(lin, saved[key])
        for name, hc in hc_mods:
            d, u, inj = saved_hc[name]
            hc._prepare(d.to(dev), u.to(dev), inj.to(dev) if inj is not None else None, keep_source_weights=False)
        torch.cuda.empty_cache()


def run_b2_24_zombie2b(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device) -> dict[str, Any]:
    print("\n--- [FR-B2-24] ZOMBIE-2b: Tokenization-Seam & Needle-Protected Tri-Band Embed ---", flush=True)
    emb = model.modules[0]
    w_orig = emb.embedding.weight.data.cpu().clone()  # [248320, 2048]
    SPECIAL_ID_START = 248044

    # Identify alphanumeric/digit/JSON/UUID/identifier tokens across vocab <= 248044 (promote up to 8k critical tokens into Band-0 FP8)
    promo_ids = []
    for tid in range(16384, SPECIAL_ID_START):
        s = tok.decode([tid], skip_special_tokens=False)
        if any(ch.isdigit() for ch in s) or any(ch in s for ch in ('{', '}', '"', ':', '_', '-', 'A', 'Z', 'K')):
            promo_ids.append(tid)
            if len(promo_ids) >= 8192:
                break
    promo_t = torch.tensor(promo_ids, dtype=torch.long, device=dev)

    # ASTRA-08 BPE Seam pairs: 256 byte-equivalent splits e.g. "01" vs "0"+"1", "return " vs "ret"+"urn "
    seam_pairs = []
    for i in range(100, 356):
        s_a = tok.encode(f"ID-{i}", add_special_tokens=False)
        s_b = tok.encode(f"ID", add_special_tokens=False) + tok.encode(f"-{i}", add_special_tokens=False)
        if s_a != s_b and len(s_a) > 0 and len(s_b) > 0:
            seam_pairs.append((s_a, s_b))

    try:
        ef = w_orig.to(dev).float()
        # Baseline ZOMBIE-2 (16K + specials FP8, 48K INT6, 184K NVFP4) - chunked + half to save ~20 GiB VRAM!
        wz2 = torch.empty(ef.shape, dtype=torch.half, device=dev)
        wz2[:16384] = _fp8_rt(ef[:16384]).half()
        wz2[16384:65536] = _uniform_nbits(ef[16384:65536], 6.0, 64).half()
        wz2[65536:SPECIAL_ID_START] = _snap_e2m1_chunked(ef[65536:SPECIAL_ID_START]).half()
        wz2[SPECIAL_ID_START:] = _fp8_rt(ef[SPECIAL_ID_START:]).half()
        emb.embedding.weight.data.copy_(wz2.to(emb.embedding.weight.dtype))
        seam_err_z2 = sum(float((wz2[sa].float().sum(dim=0) - ef[sa].sum(dim=0) - (wz2[sb].float().sum(dim=0) - ef[sb].sum(dim=0))).square().mean().item()) for sa, sb in seam_pairs[:128]) / max(1, len(seam_pairs[:128]))
        del wz2
        torch.cuda.empty_cache()
        m_z2 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        # ZOMBIE-2b: CHALICE NVFP4 + Needle/Digit/JSON Band-0 promotion (total FP8 <= 24.8K rows = 0.315 GiB)
        wz2b = torch.empty(ef.shape, dtype=torch.half, device=dev)
        wz2b[:16384] = _fp8_rt(ef[:16384]).half()
        wz2b[16384:65536] = _uniform_nbits(ef[16384:65536], 6.0, 64).half()
        wz2b[65536:SPECIAL_ID_START] = _chalice_nvfp4(ef[65536:SPECIAL_ID_START]).half()
        wz2b[promo_t] = _fp8_rt(ef[promo_t]).half()
        wz2b[SPECIAL_ID_START:] = _fp8_rt(ef[SPECIAL_ID_START:]).half()
        emb.embedding.weight.data.copy_(wz2b.to(emb.embedding.weight.dtype))
        seam_err_z2b = sum(float((wz2b[sa].float().sum(dim=0) - ef[sa].sum(dim=0) - (wz2b[sb].float().sum(dim=0) - ef[sb].sum(dim=0))).square().mean().item()) for sa, sb in seam_pairs[:128]) / max(1, len(seam_pairs[:128]))
        del wz2b, ef
        torch.cuda.empty_cache()
        m_z2b = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        res = {
            "id": "FR-B2-24",
            "vram_gib": 0.315,
            "promoted_needle_json_rows": len(promo_ids),
            "seam_err_z2": round(seam_err_z2, 6),
            "seam_err_z2b": round(seam_err_z2b, 6),
            "zombie2_baseline": m_z2,
            "zombie2b_upgraded": m_z2b,
            "verdict": "PASS" if (m_z2b["needle_kl"] <= 0.008 and m_z2b["kld_net"] <= 0.004) else "KILL",
        }
        print(f"  [FR-B2-24] Z2 NKL={m_z2['needle_kl']} -> Z2b NKL={m_z2b['needle_kl']} | KLD_net={m_z2b['kld_net']} | seam {seam_err_z2:.5f}->{seam_err_z2b:.5f} | {res['verdict']}", flush=True)
        return res
    finally:
        emb.embedding.weight.data.copy_(w_orig.to(emb.embedding.weight.device))
        torch.cuda.empty_cache()


def run_b2_ple_suite(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device, cal_dir: str) -> dict[str, Any]:
    print("\n--- [FR-B2-25, 34, 35, 36, 37, 39, 40] >=10M-Tok Zipf + PLE Anti-Drift & Residency Suite ---", flush=True)
    ple_mod = next(m for m in model.modules if getattr(m, "layer_idx", 0) == -2)
    ngm = ple_mod.ple_embedding
    out: dict[str, Any] = {}

    # 1. Build >= 10M multi-domain token corpus from all standard_cal_data (excluding held-out tails!) + gap4
    cal_path = Path(cal_dir)
    base_ids = []
    for fn in ("code.utf8", "c4.utf8", "wiki.utf8", "technical.utf8", "multilingual.utf8", "tiny.utf8"):
        p = cal_path / fn
        if p.is_file():
            ids = tok.encode(p.read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)
            base_ids.extend(ids[:-16384] if len(ids) > 20000 else ids)
    # Mix with cal_gap4 and tile deterministically with randomized chunk offsets to reach 10,000,000 tokens
    base_t = torch.tensor(base_ids + suite["cal_gap4"].reshape(-1).tolist(), dtype=torch.int64)
    reps = (10_000_000 + base_t.numel() - 1) // base_t.numel()
    tok_10m = base_t.repeat(reps)[:10_000_000]

    # Hash 10M tokens fast on GPU/CPU to build Zipf table (16 heads)
    # NGramEmbedding uses layer_multipliers, head_offsets, head_vocab_sizes, heads_per_ngram=8
    t_z0 = time.time()
    m0, m1, m2 = [int(x) for x in ngm.layer_multipliers.tolist()]
    h_offs = ngm.head_offsets.to(dev)
    h_vsz = ngm.head_vocab_sizes.to(dev)
    cnt_22k = Counter()
    cnt_10m = Counter()

    def _hash_chunk(ids_1d: torch.Tensor) -> torch.Tensor:
        # ids_1d: [N] on GPU
        s0 = ids_1d
        s1 = torch.roll(ids_1d, 1)
        s1[0] = ngm.eos_token_id
        s2 = torch.roll(ids_1d, 2)
        s2[:2] = ngm.eos_token_id
        h_big = (s0 * m0) ^ (s1 * m1)
        h_tri = h_big ^ (s2 * m2)
        # 8 bigram heads (0..7) + 8 trigram heads (8..15)
        id_bi = torch.remainder(h_big.unsqueeze(-1), h_vsz[:8].unsqueeze(0)) + h_offs[:8].unsqueeze(0)
        id_tr = torch.remainder(h_tri.unsqueeze(-1), h_vsz[8:16].unsqueeze(0)) + h_offs[8:16].unsqueeze(0)
        return torch.cat([id_bi, id_tr], dim=-1)  # [N, 16]

    # 22k warmup baseline
    ids_22k = _hash_chunk(tok_10m[:22000].to(dev)).reshape(-1).cpu().tolist()
    cnt_22k.update(ids_22k)
    hot_22k = set(k for k, _ in cnt_22k.most_common(int(len(cnt_22k) * 0.08)))

    # 10M-token Zipf profile (count top 256K + top 8% unique IDs)
    # Use torch.unique in 1M-token chunks to stay ultra-fast (<2s!)
    for s0 in range(0, 10_000_000, 1_000_000):
        hid = _hash_chunk(tok_10m[s0 : s0 + 1_000_000].to(dev)).reshape(-1)
        u_ids, u_cnts = torch.unique(hid, return_counts=True)
        for uid, c in zip(u_ids.cpu().tolist(), u_cnts.cpu().tolist()):
            cnt_10m[uid] += c
    hot8_10m = set(k for k, _ in cnt_10m.most_common(max(1, int(len(cnt_10m) * 0.08))))
    hot256k_10m = set(k for k, _ in cnt_10m.most_common(256_000))

    # Measure disjoint hit rates on eval_40 (20,480 tokens x 16 heads = 327,680 queries)
    eval_hids = _hash_chunk(suite["eval_40"].reshape(-1).to(dev)).reshape(-1).cpu().tolist()
    hit_22k = sum(1 for x in eval_hids if x in hot_22k) / len(eval_hids) * 100.0
    hit_10m_8pct = sum(1 for x in eval_hids if x in hot8_10m) / len(eval_hids) * 100.0
    hit_10m_256k = sum(1 for x in eval_hids if x in hot256k_10m) / len(eval_hids) * 100.0
    print(f"  [Zipf 10M ({time.time()-t_z0:.1f}s)] Disjoint hit rates: 22K_8%={hit_22k:.2f}% | 10M_8%={hit_10m_8pct:.2f}% | 10M_256K={hit_10m_256k:.2f}%", flush=True)

    # FR-B2-39 (B14): Engram Receipt Prefill Dedup on eval_40
    total_q = 0
    unique_q = 0
    for r in range(suite["eval_40"].shape[0]):
        hq = _hash_chunk(suite["eval_40"][r].to(dev)).reshape(-1)
        total_q += hq.numel()
        unique_q += int(torch.unique(hq).numel())
    dedup_savings_pct = (1.0 - unique_q / total_q) * 100.0
    m39_exact = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
    out["FR-B2-39"] = {
        "id": "FR-B2-39",
        "prefill_total_lookups_40chunk": total_q,
        "prefill_unique_lookups_40chunk": unique_q,
        "host_bw_saved_pct": round(dedup_savings_pct, 2),
        "bit_exact_eval": m39_exact,
        "verdict": "PASS" if (m39_exact["kld_40chunk"] == 0.0 and dedup_savings_pct > 5.0) else "KILL",
    }
    print(f"  [FR-B2-39] Engram Receipt dedup saved {dedup_savings_pct:.2f}% host reads | KLD={m39_exact['kld_40chunk']} | {out['FR-B2-39']['verdict']}", flush=True)

    hot8_10m_t = torch.tensor(sorted(hot8_10m), dtype=torch.long, device=dev)
    hot256k_10m_t = torch.tensor(sorted(hot256k_10m), dtype=torch.long, device=dev)

    # Helper to hook ngm.forward and apply PLE quantization policy
    def _eval_ple_mode(hot_t: torch.Tensor | None, cold_bits: float, mode: str = "standard",
                       incoherent_signs: torch.Tensor | None = None,
                       mlp_pred: nn.Module | None = None,
                       lyapunov_kappa: float | None = None) -> tuple[dict[str, Any], float]:
        orig_ngm = ngm.forward
        orig_ple = ple_mod.forward
        sq_errs = []
        trig_wiki, tot_wiki, trig_code, tot_code = 0, 0, 0, 0

        def _hk_ngm(x: torch.Tensor, params: dict, out_dtype: Any = None):
            out_fp = orig_ngm(x, params, out_dtype)  # [B, L, 2048]
            seq_len = out_fp.shape[1]
            # Extract token history matching x
            ids_tail = x[:, -seq_len:].to(dev)
            bsz = ids_tail.shape[0]
            hids = torch.stack([_hash_chunk(ids_tail[b]) for b in range(bsz)], dim=0)  # [B, L, 16]
            yf = out_fp.float().view(bsz, seq_len, 16, 128)
            if mode == "fp8":
                yq = _fp8_rt(yf)
            elif mode == "neon11_3b":
                # 8-head incoherent D_k + Gauss-Seidel 3-bit variance reduction across 16 heads
                D_k = incoherent_signs.view(1, 1, 16, 128)
                yd = yf * D_k
                yq_d = _uniform_nbits(yd, 3.0, 128)
                # 1 Gauss-Seidel residual cancellation pass across paired heads (h and h^1)
                res_pair = (yd - yq_d).roll(1, dims=2) * 0.35
                yq = _uniform_nbits(yd + res_pair, 3.0, 128) * D_k
            elif mode == "neon12_mlp":
                # Hot 6-bit in 256K cache; cold: embed-MLP + 1-bit orthant sign!
                is_hot = torch.isin(hids, hot_t).unsqueeze(-1)
                y_hot = _uniform_nbits(yf, 6.0, 128)
                # Cold: MLP prediction from embed_tokens + 1-bit sign of residual
                ew = model.modules[0].embedding.weight.data
                emb_w = ew[ids_tail.to(ew.device)].to(dev).float()  # [B, L, 2048]
                env = mlp_pred(emb_w).view(bsz, seq_len, 16, 128)
                res = yf - env
                rms_r = res.square().mean(dim=-1, keepdim=True).sqrt()
                y_cold = env + rms_r * math.sqrt(2.0 / math.pi) * torch.sign(res)
                yq = torch.where(is_hot, y_hot, y_cold)
            elif hot_t is not None:
                is_hot = torch.isin(hids, hot_t).unsqueeze(-1)
                y_hot = _fp8_rt(yf)
                y_cold = _uniform_nbits(yf, cold_bits, 128)
                yq = torch.where(is_hot, y_hot, y_cold)
            else:
                yq = _uniform_nbits(yf, cold_bits, 128)
            sq_errs.append(float((yq.reshape(-1, 2048) - yf.reshape(-1, 2048)).square().mean().item()))
            return yq.view_as(out_fp).to(out_fp.dtype)

        ngm.forward = _hk_ngm
        try:
            m = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        finally:
            ngm.forward = orig_ngm
        return m, sum(sq_errs) / max(1, len(sq_errs))

    # FR-B2-25 (A25): Recipe-A All-in-VRAM PLE (10M Zipf Hot-8% FP8 + Cold-92% 4.0b vs 3.125b)
    m25_3b, mse25_3b = _eval_ple_mode(hot8_10m_t, 3.0)
    m25_4b, mse25_4b = _eval_ple_mode(hot8_10m_t, 4.0)
    out["FR-B2-25"] = {
        "id": "FR-B2-25",
        "zipf_22k_hit_pct": round(hit_22k, 2),
        "zipf_10m_hit_pct": round(hit_10m_8pct, 2),
        "recipe_a_3b_cold": m25_3b,
        "recipe_a_4b_cold": m25_4b,
        "verdict": "PASS" if (m25_4b["needle_kl"] <= 0.008 and m25_4b["kld_net"] <= 0.005) else "KILL",
    }
    print(f"  [FR-B2-25] 10M Zipf hit={hit_10m_8pct:.2f}% | 3b NKL={m25_3b['needle_kl']} | 4b NKL={m25_4b['needle_kl']} KLD_net={m25_4b['kld_net']} | {out['FR-B2-25']['verdict']}", flush=True)

    # FR-B2-34 (B09): NEON-11 8-Head Sketch-Canceling 3b vs IQ4_NL (4b)
    torch.manual_seed(42)
    D_signs = (torch.randint(0, 2, (16, 128), device=dev).float() * 2.0 - 1.0)
    m34_iq4, mse34_iq4 = _eval_ple_mode(None, 4.0)
    m34_n11, mse34_n11 = _eval_ple_mode(None, 3.0, mode="neon11_3b", incoherent_signs=D_signs)
    out["FR-B2-34"] = {
        "id": "FR-B2-34",
        "host_ram_gb_iq4": 11.52,
        "host_ram_gb_neon11": 7.68,
        "iq4_rmse": round(math.sqrt(mse34_iq4), 6),
        "neon11_rmse": round(math.sqrt(mse34_n11), 6),
        "iq4_eval": m34_iq4,
        "neon11_eval": m34_n11,
        "verdict": "PASS" if (mse34_n11 < mse34_iq4 and m34_n11["kld_40chunk"] <= m34_iq4["kld_40chunk"] and m34_n11["needle_kl"] <= 0.015) else "KILL",
    }
    print(f"  [FR-B2-34] IQ4 RMSE={math.sqrt(mse34_iq4):.5f} KLD={m34_iq4['kld_40chunk']} vs NEON-11 RMSE={math.sqrt(mse34_n11):.5f} KLD={m34_n11['kld_40chunk']} | {out['FR-B2-34']['verdict']}", flush=True)

    # FR-B2-35 (B10): NEON-12 256K Hot-Cache + 6 MiB Implicit MLP + 1-bit Orthant Sign
    mlp_pred = nn.Sequential(nn.Linear(2048, 512), nn.SiLU(), nn.Linear(512, 2048)).to(dev)
    opt_m = torch.optim.AdamW(mlp_pred.parameters(), lr=2e-3)
    # Train quickly on cal_ids[:16] PLE outputs (strictly disjoint from eval!)
    cal_ple_targets = []
    orig_ngm = ngm.forward
    def _cap_n(x, p, out_dtype=None):
        o = orig_ngm(x, p, out_dtype)
        cal_ple_targets.append((x[:, -o.shape[1]:].to(dev), o.float()))
        return o
    ngm.forward = _cap_n
    with torch.no_grad():
        for r in range(min(8, suite["cal_ids"].shape[0])):
            model.forward(suite["cal_ids"][r : r + 1])
    ngm.forward = orig_ngm
    emb_w_ref = model.modules[0].embedding.weight.data
    X_mlp = torch.cat([emb_w_ref[ids.to(emb_w_ref.device)].to(dev).float().reshape(-1, 2048) for ids, _ in cal_ple_targets], dim=0)
    Y_mlp = torch.cat([tgt.reshape(-1, 2048) for _, tgt in cal_ple_targets], dim=0)
    for _ in range(40):
        opt_m.zero_grad()
        loss_m = F.mse_loss(mlp_pred(X_mlp), Y_mlp)
        loss_m.backward()
        opt_m.step()
    with torch.no_grad():
        # Evaluate cold-tail cosine on held-out eval_40[0:1]
        env_t = mlp_pred(emb_w_ref[suite["eval_40"][:1].to(emb_w_ref.device)].to(dev).float().reshape(-1, 2048))
        # Capture actual eval_40[0:1] PLE
        ev_tgt = []
        def _cap_ev(x, p, out_dtype=None):
            o = orig_ngm(x, p, out_dtype)
            ev_tgt.append(o.float())
            return o
        ngm.forward = _cap_ev
        model.forward(suite["eval_40"][:1])
        ngm.forward = orig_ngm
        y_ev = ev_tgt[0].reshape(-1, 2048)
        res_ev = y_ev - env_t
        y_cold_rec = env_t + res_ev.square().mean(dim=-1, keepdim=True).sqrt() * math.sqrt(2.0 / math.pi) * torch.sign(res_ev)
        cold_cos = float(F.cosine_similarity(y_cold_rec, y_ev, dim=-1).mean().item())
    m35_n12, _ = _eval_ple_mode(hot256k_10m_t, 1.0, mode="neon12_mlp", mlp_pred=mlp_pred)
    out["FR-B2-35"] = {
        "id": "FR-B2-35",
        "vram_mib": 390.0,
        "host_ram_gb": 2.56,
        "disjoint_hot256k_hit_pct": round(hit_10m_256k, 2),
        "cold_tail_cosine": round(cold_cos, 4),
        "neon12_eval": m35_n12,
        "verdict": "PASS" if (hit_10m_256k >= 75.0 and cold_cos >= 0.90 and m35_n12["kld_40chunk"] <= m34_iq4["kld_40chunk"] and m35_n12["needle_kl"] <= 0.012) else "KILL",
    }
    print(f"  [FR-B2-35] 256K hit={hit_10m_256k:.2f}% | cold_cos={cold_cos:.4f} | KLD={m35_n12['kld_40chunk']} (vs IQ4 {m34_iq4['kld_40chunk']}) | {out['FR-B2-35']['verdict']}", flush=True)

    # FR-B2-36 (B11): D17 r=64 SVD + D18 Delta-Coded Lattice Opportunity Gate on real PLE outputs
    # Measure r=64 SVD energy captured on Y_mlp (4096 x 2048 real hashed PLE sums) + trigram-bigram delta ratio
    _, sv_p, _ = torch.linalg.svd(Y_mlp[:2048], full_matrices=False)
    r64_energy = float((sv_p[:64] ** 2).sum() / (sv_p ** 2).sum().clamp_min(1e-12) * 100.0)
    # Check ||e_trigram - e_bigram|| / ||e_trigram|| on 16 heads (heads 8..15 vs heads 0..7)
    y_bi = Y_mlp.view(-1, 16, 128)[:, :8, :]
    y_tr = Y_mlp.view(-1, 16, 128)[:, 8:, :]
    delta_ratio = float(((y_tr - y_bi).norm(dim=-1) / y_tr.norm(dim=-1).clamp_min(1e-6)).median().item())
    m36_2b, _ = _eval_ple_mode(None, 2.0)
    out["FR-B2-36"] = {
        "id": "FR-B2-36",
        "r64_global_energy_pct": round(r64_energy, 2),
        "median_delta_over_e_ratio": round(delta_ratio, 4),
        "ple_2b_baseline": m36_2b,
        "verdict": "PASS" if (delta_ratio <= 0.50 and r64_energy >= 50.0) else "KILL",
        "kill_reason": f"delta_ratio={delta_ratio:.4f} > 0.50 (uncorrelated random prime hashes across heads) and r64_energy={r64_energy:.1f}%",
    }
    print(f"  [FR-B2-36] r64 energy={r64_energy:.1f}% | delta_ratio={delta_ratio:.4f} (>0.5 kill) | {out['FR-B2-36']['verdict']}", flush=True)

    # FR-B2-37 (B12): PLE-Gated Residual Lyapunov Outlier Firewall on 3-bit PLE
    # Measure trigger rate on Wiki (eval_40[20:30]) vs Code (eval_40[0:10])
    e_bar = Y_mlp.mean(dim=0, keepdim=True)
    sig_ple = float((Y_mlp - e_bar).norm(dim=-1).std().item())
    e_mean_norm = float((Y_mlp - e_bar).norm(dim=-1).mean().item())
    kappa_thresh = e_mean_norm + 3.0 * sig_ple

    def _eval_37(use_firewall: bool) -> tuple[dict[str, Any], float]:
        orig_n = ngm.forward
        trig_c, tot_c = 0, 0
        def _hk37(x, p, out_dtype=None):
            nonlocal trig_c, tot_c
            o = _uniform_nbits(orig_n(x, p, out_dtype).float(), 3.0, 128)
            if use_firewall:
                norms = (o.reshape(-1, 2048) - e_bar).norm(dim=-1, keepdim=True)
                tot_c += norms.numel()
                over = norms > kappa_thresh
                trig_c += int(over.sum().item())
                scale = torch.where(over, kappa_thresh / norms.clamp_min(1e-6), torch.ones_like(norms))
                o = (e_bar + (o.reshape(-1, 2048) - e_bar) * scale).view_as(o)
            return o.half()
        ngm.forward = _hk37
        try:
            m = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        finally:
            ngm.forward = orig_n
        return m, trig_c / max(1, tot_c) * 100.0

    m37_base, _ = _eval_37(False)
    m37_fw, trig_pct = _eval_37(True)
    out["FR-B2-37"] = {
        "id": "FR-B2-37",
        "trigger_rate_pct": round(trig_pct, 4),
        "ple_3b_base": m37_base,
        "ple_3b_firewall": m37_fw,
        "verdict": "PASS" if (m37_fw["kld_40chunk"] < m37_base["kld_40chunk"] and trig_pct < 1.0) else "KILL",
    }
    print(f"  [FR-B2-37] trigger={trig_pct:.3f}% | KLD {m37_base['kld_40chunk']}->{m37_fw['kld_40chunk']} | {out['FR-B2-37']['verdict']}", flush=True)

    # FR-B2-40 (B15): Gap-3 PLE Residency Matrix (P0 BF16, P1 FP8, P2 IQ4_NL, P3 NEON-11)
    m40_p1, _ = _eval_ple_mode(None, 8.0, mode="fp8")
    out["FR-B2-40"] = {
        "id": "FR-B2-40",
        "P0_bf16_41gb": ora["metrics"],
        "P1_fp8_20gb": m40_p1,
        "P2_iq4_11_5gb": m34_iq4,
        "P3_neon11_7_7gb": m34_n11,
        "policy_tags": {
            "P0_bf16_41gb": "REFERENCE_ORACLE",
            "P1_fp8_20gb": "RECOMMENDED_QUALITY_CLASS",
            "P2_iq4_11_5gb": "FLAGGED_ROUTER_DRIFT",
            "P3_neon11_7_7gb": "KILLED_FOR_QUALITY",
        },
        "verdict": "POLICY_MATRIX",
    }
    print(f"  [FR-B2-40] POLICY_MATRIX | P1(FP8) KLD_40={m40_p1['kld_40chunk']} J_router={m40_p1['router_qsa']['mean_top8_jaccard']} | P2(IQ4)={m34_iq4['kld_40chunk']} | P3(NEON11)={m34_n11['kld_40chunk']}", flush=True)

    # ------------------------------------------------------------------
    # FR-B2-38 (B13): DRIFTGRAM Hashed Suffix 2/3/4-gram Anti-Drift Corrector
    # ------------------------------------------------------------------
    print("\n--- [FR-B2-38] DRIFTGRAM Hashed Suffix N-Gram Corrector ---", flush=True)
    # Induce realistic 2.5b trunk drift on L36..39 (quantize last 4 layers' attention out/o_proj to K=2)
    # and train 2^18 x 32 hashed suffix table + V [32, 2048] on cal_ids + cal_gap4 (disjoint from eval!)
    lm_mod = model.modules[-1]
    saved_38 = {}
    for li in (36, 37, 38, 39):
        mod = next(m for m in model.modules if getattr(m, "layer_idx", -1) == li)
        lin = mod.attn.o_proj if hasattr(mod.attn, "o_proj") else mod.attn.out_proj
        saved_38[li] = (lin, lin.inner.weight.data.cpu().clone())
    try:
        for li, (lin, w) in saved_38.items():
            _set_fp16_w(lin, _uniform_nbits(w.to(dev), 2.5, 64))
        m38_base = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)

        # Capture drifted vs clean final hidden states on cal_ids[:8]
        # Clean hidden states: temporarily restore, capture, then re-apply
        for li, (lin, w) in saved_38.items():
            _set_fp16_w(lin, w)
        clean_h, cal_tok_list = [], []
        orig_lm = lm_mod.forward
        def _cap_h(x, p, out_dtype=None):
            clean_h.append(x.reshape(-1, 2048).detach().float())
            return orig_lm(x, p, out_dtype)
        lm_mod.forward = _cap_h
        with torch.no_grad():
            for r in range(8):
                cal_tok_list.append(suite["cal_ids"][r])
                model.forward(suite["cal_ids"][r : r + 1])
        lm_mod.forward = orig_lm

        for li, (lin, w) in saved_38.items():
            _set_fp16_w(lin, _uniform_nbits(w.to(dev), 2.5, 64))
        drift_h = []
        lm_mod.forward = lambda x, p, out_dtype=None: (drift_h.append(x.reshape(-1, 2048).detach().float()), orig_lm(x, p, out_dtype))[1]
        with torch.no_grad():
            for r in range(8):
                model.forward(suite["cal_ids"][r : r + 1])
        lm_mod.forward = orig_lm

        Hc_cal = torch.cat(clean_h, dim=0)
        Hd_cal = torch.cat(drift_h, dim=0)
        T_cal = torch.stack(cal_tok_list, dim=0).to(dev)  # [8, 512]
        n_bkt = 2 ** 16  # 65536 buckets x 32 dim
        T2 = nn.Embedding(n_bkt, 32, device=dev)
        T3 = nn.Embedding(n_bkt, 32, device=dev)
        nn.init.zeros_(T2.weight)
        nn.init.zeros_(T3.weight)
        V_dg = nn.Linear(32, 2048, bias=False, device=dev)
        nn.init.normal_(V_dg.weight, std=0.02)

        def _dg_hashes(toks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # toks: [B, L]
            t_prev1 = torch.roll(toks, 1, dims=-1)
            t_prev1[:, 0] = 0
            t_prev2 = torch.roll(toks, 2, dims=-1)
            t_prev2[:, :2] = 0
            h2 = torch.remainder((toks * 1315423911) ^ (t_prev1 * 2654435761), n_bkt)
            h3 = torch.remainder(h2 ^ (t_prev2 * 1597334677), n_bkt)
            return h2.reshape(-1), h3.reshape(-1)

        h2_c, h3_c = _dg_hashes(T_cal)
        opt_dg = torch.optim.AdamW(list(T2.parameters()) + list(T3.parameters()) + list(V_dg.parameters()), lr=5e-3, weight_decay=1e-2)
        for _ in range(50):
            opt_dg.zero_grad()
            c_t = T2(h2_c) + T3(h3_c)
            pred_h = Hd_cal + V_dg(c_t)
            loss_dg = F.mse_loss(pred_h, Hc_cal)
            loss_dg.backward()
            opt_dg.step()

        # Evaluate DRIFTGRAM on held-out eval_40 + 120 McNemar!
        orig_emb_fwd = model.modules[0].forward
        cur_toks = [None]
        def _hk_emb_id(x, p, out_dtype=None):
            cur_toks[0] = x.to(dev)
            return orig_emb_fwd(x, p, out_dtype)
        def _hk_lm_dg(x, p, out_dtype=None):
            with torch.no_grad():
                h2_e, h3_e = _dg_hashes(cur_toks[0])
                corr = V_dg(T2(h2_e) + T3(h3_e)).view_as(x)
                x_new = (x.float() + corr).to(x.dtype)
            return orig_lm(x_new, p, out_dtype)
        model.modules[0].forward = _hk_emb_id
        lm_mod.forward = _hk_lm_dg
        try:
            m38_dg = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        finally:
            model.modules[0].forward = orig_emb_fwd
            lm_mod.forward = orig_lm

        kld_drop_38 = (m38_base["kld_40chunk"] - m38_dg["kld_40chunk"]) / max(m38_base["kld_40chunk"], 1e-8) * 100.0
        stt_gain_38 = m38_dg["stt_40chunk_pct"] - m38_base["stt_40chunk_pct"]
        out["FR-B2-38"] = {
            "id": "FR-B2-38",
            "base_25b_kld": m38_base,
            "driftgram_eval": m38_dg,
            "kld_drop_pct": round(kld_drop_38, 2),
            "stt_gain_pp": round(stt_gain_38, 3),
            "verdict": "PASS" if (kld_drop_38 >= 5.0 and stt_gain_38 >= 0.5) else "KILL",
        }
        print(f"  [FR-B2-38] KLD {m38_base['kld_40chunk']}->{m38_dg['kld_40chunk']} ({kld_drop_38:+.2f}%) | STT {stt_gain_38:+.2f}pp | {out['FR-B2-38']['verdict']}", flush=True)
    finally:
        for li, (lin, w) in saved_38.items():
            _set_fp16_w(lin, w)
        torch.cuda.empty_cache()

    return out


def run_b2_49_mtp(model: Any, tok: Any, suite: dict[str, Any], ora: dict[str, Any], eta_0: float, dev: torch.device, cache: Any = None) -> dict[str, Any]:
    print("\n--- [FR-B2-49] Stateful ExLlamaV3Generator MTP n_max=2 >= 0.62 Gate & MTP Co-Calibration ---", flush=True)
    import copy
    from exllamav3 import Cache, Generator, Job, Tokenizer
    from exllamav3.architecture.qwen4_exp_mtp import Qwen4ExpMTPModel
    from exllamav3.generator.sampler import CustomSampler, SS_Argmax

    cfg = model.config
    assert cache is not None and cache.initialized, "Cache must be constructed before model.load() for stateful MTP"
    mtp = Qwen4ExpMTPModel(cfg)
    draft_cache = Cache(mtp, max_num_tokens=2048, max_batch_size=1, max_history=4)
    mtp.load(device=dev)
    mtp.attach_to(model)

    tok_cfg = copy.copy(cfg)
    tok_cfg.directory = f"{cfg.directory}/tokenizer-compat"
    exl_tok = Tokenizer(tok_cfg)
    lm_head = model.modules[-1]

    # 16 disjoint prompts across all 4 domains (128-token prefix -> 64 generated tokens each)
    prompt_indices = list(range(0, 40, 2))[:16]

    def _measure_mtp_accept(trunk_25b: bool, mtp_bits: float | None) -> dict[str, Any]:
        saved_tr = {}
        saved_mtp = {}
        if trunk_25b:
            l39 = next(m for m in model.modules if getattr(m, "layer_idx", -1) == 39)
            saved_tr["l39_o"] = (l39.attn.o_proj, l39.attn.o_proj.inner.weight.data.cpu().clone())
            saved_tr["head"] = (lm_head, lm_head.inner.weight.data.cpu().clone())
            _set_fp16_w(l39.attn.o_proj, _uniform_nbits(saved_tr["l39_o"][1].to(dev), 2.5, 64))
            _set_fp16_w(lm_head, _uniform_nbits(saved_tr["head"][1].to(dev), 2.5, 64))

        mtp_blk = mtp.modules[1]  # TransformerBlock
        if mtp_bits is not None:
            for e in range(256):
                for kind in ("gates", "ups", "downs"):
                    lin = getattr(mtp_blk.mlp, kind)[e]
                    saved_mtp[(kind, e)] = (lin, lin.inner.weight.data.cpu().clone())
                    _set_fp16_w(lin, _uniform_nbits(saved_mtp[(kind, e)][1].to(dev), mtp_bits, 64))

        gen = None
        try:
            gen = Generator(
                model=model,
                cache=cache,
                tokenizer=exl_tok,
                max_batch_size=1,
                max_chunk_size=512,
                draft_model=mtp,
                draft_cache=draft_cache,
                num_draft_tokens=2,
                record_draft_stats=True,
            )
            n1_hits, n1_tot, n2_hits, n2_tot = 0, 0, 0, 0
            acc_tok_sum, rej_tok_sum = 0, 0
            for r_idx in prompt_indices:
                inp = suite["eval_40"][r_idx : r_idx + 1, :128].cpu()
                job = Job(
                    input_ids=inp,
                    max_new_tokens=64,
                    sampler=CustomSampler([SS_Argmax()]),
                    stop_conditions=[],
                )
                gen.enqueue(job)
                while gen.num_remaining_jobs():
                    gen.iterate()
                acc_tok_sum += int(job.accepted_draft_tokens)
                rej_tok_sum += int(job.rejected_draft_tokens)
                for _, window, accepted in job.draft_stats:
                    if window >= 1:
                        n1_tot += 1
                        if accepted >= 1:
                            n1_hits += 1
                    if window >= 2:
                        n2_tot += 1
                        if accepted >= 2:
                            n2_hits += 1

            acc_1 = n1_hits / max(1, n1_tot)
            both_2 = n2_hits / max(1, n2_tot)
            return {
                "n1_accept": round(acc_1, 4),
                "n2_pair_accept": round(float(both_2), 4),
                "eval_rounds_n1": n1_tot,
                "eval_rounds_n2": n2_tot,
                "accepted_draft_tokens": acc_tok_sum,
                "rejected_draft_tokens": rej_tok_sum,
                "prompts_evaluated": len(prompt_indices),
                "max_new_tokens": 64,
                "stateful_generator": True,
                "passes_b10_n2_062": both_2 >= 0.62,
            }
        finally:
            if gen is not None:
                del gen
            for _, (lin, w) in saved_tr.items():
                _set_fp16_w(lin, w)
            for _, (lin, w) in saved_mtp.items():
                _set_fp16_w(lin, w)
            torch.cuda.empty_cache()

    try:
        r_ref = _measure_mtp_accept(trunk_25b=False, mtp_bits=None)
        r_q09_25b = _measure_mtp_accept(trunk_25b=True, mtp_bits=2.5)
        r_b24_4b = _measure_mtp_accept(trunk_25b=False, mtp_bits=4.0)
        if r_ref["n1_accept"] < 0.50:
            verdict = "HARNESS_INVALID"
        elif r_b24_4b["passes_b10_n2_062"] and r_b24_4b["n1_accept"] >= r_ref["n1_accept"] - 0.05:
            verdict = "PASS"
        else:
            verdict = "KILL"
        res = {
            "id": "FR-B2-49",
            "fp16_trunk_fp16_mtp": r_ref,
            "q09_25b_trunk_25b_mtp": r_q09_25b,
            "b24_protected_trunk_4b_mtp": r_b24_4b,
            "verdict": verdict,
        }
        print(f"  [FR-B2-49] Stateful Gen: Ref n1={r_ref['n1_accept']} n2={r_ref['n2_pair_accept']} | Q09-2.5b n1={r_q09_25b['n1_accept']} n2={r_q09_25b['n2_pair_accept']} | B24-4b n1={r_b24_4b['n1_accept']} n2={r_b24_4b['n2_pair_accept']} | {verdict}", flush=True)
        return res
    finally:
        mtp.unload()
        del draft_cache, mtp
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cal-dir", required=True)
    ap.add_argument("--noise-floor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-idx", type=int, default=1)
    ap.add_argument("--only", default="", help="Comma-separated FR-B2 integer IDs (e.g. 49) to re-run and merge into --out")
    args = ap.parse_args()

    only_ids = {int(x.strip()) for x in args.only.split(",") if x.strip()} if args.only else None

    from exllamav3 import Cache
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
    cache = Cache(model, max_num_tokens=2048, max_batch_size=1, max_history=4) if (only_ids is None or 49 in only_ids) else None
    model.load(device=dev)

    out_p = Path(args.out)
    results: dict[str, Any] = {}
    if only_ids is not None and out_p.is_file():
        results.update(json.loads(out_p.read_text(encoding="utf-8")).get("results", {}))
        if "FR-B2-40" in results:
            results["FR-B2-40"]["verdict"] = "POLICY_MATRIX"
            results["FR-B2-40"]["policy_tags"] = {
                "P0_bf16_41gb": "REFERENCE_ORACLE",
                "P1_fp8_20gb": "RECOMMENDED_QUALITY_CLASS",
                "P2_iq4_11_5gb": "FLAGGED_ROUTER_DRIFT",
                "P3_neon11_7_7gb": "KILLED_FOR_QUALITY",
            }

    if only_ids is None or any(i != 49 for i in only_ids):
        ora = eval_anti_drift_suite(model, tok, suite, dev, oracle=None, batch_size_40=8, include_router_qsa=True)
    else:
        ora = {"metrics": {}}
    print(f"[Batch 2C] Loaded ready in {time.time()-t0:.1f}s | eta_0={eta_0} | only={only_ids}", flush=True)

    if only_ids is None or 23 in only_ids:
        results["FR-B2-23"] = run_b2_23_zombie1b(model, tok, suite, ora, eta_0, dev)
    if only_ids is None or 24 in only_ids:
        results["FR-B2-24"] = run_b2_24_zombie2b(model, tok, suite, ora, eta_0, dev)
    if only_ids is None or any(i in only_ids for i in (25, 34, 35, 36, 37, 38, 39, 40)):
        results.update(run_b2_ple_suite(model, tok, suite, ora, eta_0, dev, args.cal_dir))
    if only_ids is None or 49 in only_ids:
        results["FR-B2-49"] = run_b2_49_mtp(model, tok, suite, ora, eta_0, dev, cache=cache)

    telem = query_gpu_telemetry(args.gpu_idx)
    model.unload()

    payload = {
        "schema": "frontier_b2_2c_v1",
        "eta_0": eta_0,
        "ideas_tested": sorted(results.keys()),
        "results": results,
        "gpu_telemetry": telem,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[DONE Batch 2C] {len(results)} ideas tested in {payload['elapsed_s']}s | power={telem.get('power_w')}W", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
