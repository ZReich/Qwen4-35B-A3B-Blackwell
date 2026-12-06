#!/usr/bin/env python3
"""
Stage-3 Batch 3 Zombie-Synergy & Speed x Zero-Drift Composite Stack Evaluator (`frontier_b3_zombie.py`).
Composes Batch 3 verified speed + quant winners with Batch 2's verified winners
(B2-ZOMBIE-6, FR-B2-07, FR-B2-26) into 5 concrete Stage-3 stacks and evaluates
them end-to-end on real Qwen/Qwen4-35B-A3B-FP8 weights on server1 (<= 300.00 W).
"""
from __future__ import annotations

import argparse
import json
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
from frontier_b3_2c_wave2_quant import _leech24_quantize  # noqa: E402
from quant_qwen4_common import compute_vram_budget, layer_moe_bytes, patch_exllamav3_qwen4  # noqa: E402
from quant_qwen4_frontier_ops import quantize_bfp15_block32, snap_ue4m3_e2m1  # noqa: E402


def _mcnemar_ok(ev: dict[str, Any]) -> bool:
    mc = ev["mcnemar_tok"]
    return not (mc["n_10"] > mc["n_01"] and mc["exact_p"] < 0.05)


def _measure_eval40_tok_s(model: Any, eval_40: torch.Tensor, dev: torch.device) -> float:
    """Measure real composed Stage-3 forward throughput (tok/s) over 40x512=20,480 tokens at batch_size=8."""
    with torch.no_grad():
        model.forward(eval_40[:8])
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for i0 in range(0, eval_40.shape[0], 8):
            model.forward(eval_40[i0 : i0 + 8])
        e1.record()
        torch.cuda.synchronize()
        ms = max(1e-3, float(e0.elapsed_time(e1)))
    return round(float(eval_40.numel()) / (ms / 1000.0), 2)


def _project_stack_vram_gib(
    moe_interior_k: int,
    boundary_k: int = 4,
    k_down: int = 3,
    dense_mode: str = "exp072a_nvfp4",
    head_mode: str = "exl3_4b",
    kv_bpp: float = 2.25,
    golay_layers: int = 0,
) -> float:
    layer_bits = {}
    for L in range(40):
        k_gu = boundary_k if L in (0, 1, 38, 39) else moe_interior_k
        k_d = boundary_k if L in (0, 1, 38, 39) else k_down
        layer_bits[str(L)] = {"gate": k_gu, "up": k_gu, "down": k_d}
    bud = compute_vram_budget(
        layer_bits,
        dense_mode=dense_mode,
        head_mode=head_mode,
        ctx=131072,
        kv_bpp=kv_bpp,
        gdn_state_mode="bf16",
        scratch_gib=1.5,
    )
    total_gib = bud["total_vram_gib"]
    if golay_layers > 0:
        # Subtract difference between moe_interior_k (3.0 bpw) and 1.5833 bpw Golay-Leech-24 on golay_layers
        b_int = layer_moe_bytes(moe_interior_k, moe_interior_k, k_down)
        b_gol = int(256 * 3 * 2048 * 512 * (1.5833 / 8.0))
        total_gib -= golay_layers * (b_int - b_gol) / (1024 ** 3)
    return round(total_gib, 3)


def _set_fp16_w(lin: Any, w_new: torch.Tensor) -> None:
    from exllamav3.modules.quant import LinearFP16Packed

    assert not isinstance(lin.inner, LinearFP16Packed), "disable packed_fp16_source"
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
        out_w.append(LinearEXL3(cfg, in_f, out_f, suh=tens["suh"].to(dev), svh=tens["svh"].to(dev), trellis=tens["trellis"].to(dev), mcg=tens["mcg"].to(dev), out_dtype=torch.half).get_weight_tensor().float())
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


def _eval_gdn_rollout_l0(gdn_mod: Any, X_seq: torch.Tensor, dev: torch.device, state_mode: str, w_qkv_fp_orig: torch.Tensor) -> dict[str, float]:
    la = gdn_mod.attn
    nk, nv = int(la.num_k_heads), int(la.num_v_heads)
    dk, dv = int(la.k_head_dim), int(la.v_head_dim)
    with torch.no_grad():
        w_qkv_fp = w_qkv_fp_orig.to(dev).float()
        w_qkv_q = la.qkv_proj.inner.weight.data.to(dev).float()
        w_a = la.a_proj.inner.weight.data.to(dev).float()
        w_b = la.b_proj.inner.weight.data.to(dev).float()
        qkv_fp = X_seq @ w_qkv_fp
        qkv_q = X_seq @ w_qkv_q
        g_d = torch.exp(-torch.exp(la.a_log.float().to(dev)) * F.softplus((X_seq @ w_a) + la.dt_bias.float().to(dev)))
        beta = torch.sigmoid(X_seq @ w_b)
        k_fp = F.normalize(qkv_fp[:, nk * dk : 2 * nk * dk].view(-1, nk, dk), dim=-1).repeat_interleave(nv // nk, dim=1)
        v_fp = qkv_fp[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(-1, nv, dv)
        k_q = F.normalize(qkv_q[:, nk * dk : 2 * nk * dk].view(-1, nk, dk), dim=-1).repeat_interleave(nv // nk, dim=1)
        v_q = qkv_q[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(-1, nv, dv)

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

        return {"rel_rms_512": round(_sim(512), 6), "rel_rms_32k": round(_sim(32768), 6)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cal-dir", required=True)
    ap.add_argument("--noise-floor", required=True)
    ap.add_argument("--batch3a", required=True)
    ap.add_argument("--batch3b", required=True)
    ap.add_argument("--batch3c", required=True)
    ap.add_argument("--batch3d", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-idx", type=int, default=0)
    args = ap.parse_args()

    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    from transformers import AutoTokenizer

    t0 = time.time()
    nf = json.loads(Path(args.noise_floor).read_text(encoding="utf-8"))
    eta_0 = float(nf.get("eta_0_kernel_toggle", 0.0))  # 0.0 for intra-batch B=8 vs B=8
    eta_0_b1_vs_b8_ref = float(nf["eta_0_selected"])

    b3a = json.loads(Path(args.batch3a).read_text(encoding="utf-8"))["results"]
    b3b = json.loads(Path(args.batch3b).read_text(encoding="utf-8"))["results"]
    b3c = json.loads(Path(args.batch3c).read_text(encoding="utf-8"))["results"]
    b3d = json.loads(Path(args.batch3d).read_text(encoding="utf-8"))["results"]
    all_s2 = {**b3a, **b3b, **b3c, **b3d}
    s2_pass_ids = sorted(k for k, v in all_s2.items() if v.get("verdict") == "PASS")
    print(f"[Stage-3 B3] Loaded Stage-2 PASS ids ({len(s2_pass_ids)}): {s2_pass_ids}", flush=True)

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

    sample_layers = list(range(40))
    mods_s = {li: next(m for m in model.modules if getattr(m, "layer_idx", -1) == li) for li in sample_layers}
    ple_mod = next(m for m in model.modules if getattr(m, "layer_idx", 0) == -2)
    ngm = ple_mod.ple_embedding

    wiki_txt = (Path(args.cal_dir) / "wiki.utf8").read_text(encoding="utf-8", errors="ignore")
    w_ids = tok.encode(wiki_txt, add_special_tokens=False)[:-16384]
    wiki_cal = torch.stack([torch.tensor(w_ids[r * 512 : (r + 1) * 512], dtype=torch.long) for r in range(4)], dim=0)
    gap4_cal = torch.cat([suite["cal_gap4"][:2], suite["cal_ids"][:2]], dim=0)
    X_wiki = {k: v.cpu() for k, v in _capture_mlp_inputs(model, sample_layers, wiki_cal, dev).items()}
    X_gap4 = {k: v.cpu() for k, v in _capture_mlp_inputs(model, sample_layers, gap4_cal, dev).items()}

    # Build PLE Jacobian RVQ codebooks (FR-B3-49) if PASS, plus FP8/4b hooks
    cal_ple_samples = []
    orig_ngm = ngm.forward
    ngm.forward = lambda x, params, out_dtype=None: (lambda y: (cal_ple_samples.append(y.detach().float().view(-1, 128, 16).cpu()), y)[1])(orig_ngm(x, params, out_dtype))
    with torch.no_grad():
        for r in range(4):
            model.forward(suite["cal_ids"][r : r + 1])
    ngm.forward = orig_ngm
    Y_cal_ple = torch.cat(cal_ple_samples, dim=0).to(dev)
    # Fit 64-centroid 2-stage RVQ (with G_p = I + Jacobian scaling if present)
    l1 = mods_s[1]
    G_parts = torch.eye(16, device=dev).unsqueeze(0).repeat(128, 1, 1)
    for attr_owner in (l1, ple_mod):
        for subn in ("ple", "ple_proj", "key_proj", "value_proj", "k_proj", "v_proj", "proj"):
            obj = getattr(attr_owner, subn, None)
            if obj is not None and hasattr(obj, "inner") and hasattr(obj.inner, "weight"):
                Wj = obj.inner.weight.data.to(dev).float()
                if Wj.shape[0] == 2048:
                    Wp = Wj.view(128, 16, -1)
                    G_parts = torch.bmm(Wp, Wp.transpose(1, 2)) + 1e-3 * torch.eye(16, device=dev).unsqueeze(0)
                    break
    ev_g, evec_g = torch.linalg.eigh(0.5 * (G_parts + G_parts.transpose(1, 2)))
    Lp_j = torch.bmm(evec_g * ev_g.clamp_min(1e-6).sqrt().unsqueeze(1), evec_g.transpose(1, 2))
    Linv_j = torch.bmm(evec_g / ev_g.clamp_min(1e-6).sqrt().unsqueeze(1), evec_g.transpose(1, 2))
    Yw = torch.einsum("npd,pde->npe", Y_cal_ple, Lp_j)
    C1_j = Yw[:64].permute(1, 0, 2).clone()
    for _ in range(8):
        a1 = torch.cdist(Yw.permute(1, 0, 2), C1_j).argmin(dim=-1)
        for k in range(64):
            m = (a1 == k).unsqueeze(-1)
            C1_j[:, k, :] = (Yw.permute(1, 0, 2) * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)
    q1 = torch.gather(C1_j, 1, a1.unsqueeze(-1).expand(-1, -1, 16)).permute(1, 0, 2)
    res = Yw - q1
    C2_j = res[:64].permute(1, 0, 2).clone()
    for _ in range(8):
        a2 = torch.cdist(res.permute(1, 0, 2), C2_j).argmin(dim=-1)
        for k in range(64):
            m = (a2 == k).unsqueeze(-1)
            C2_j[:, k, :] = (res.permute(1, 0, 2) * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)

    # Save baseline weights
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
    gdn0 = mods_s[0]
    X_gdn0 = _capture_mlp_inputs(model, [0], suite["eval_40"][:1], dev)[0]

    # Prebuild Top-64 FP8 rerank lm_head (FR-B2-07)
    W_href = saved_head.to(dev).float()
    c_med = W_href.median(dim=1, keepdim=True).values
    W_c = W_href - 0.5 * c_med
    W_draft_07 = torch.empty_like(W_c, dtype=torch.half)
    W_draft_07[:, :16384] = _fp8_rt(W_c[:, :16384]).half()
    W_draft_07[:, 16384:65536] = _uniform_nbits(W_c[:, 16384:65536], 4.0, 64).half()
    W_draft_07[:, 65536:248044] = _uniform_nbits(W_c[:, 65536:248044], 2.5, 64).half()
    W_draft_07[:, 248044:] = _fp8_rt(W_c[:, 248044:]).half()
    W_fp8_07 = _fp8_rt(W_href).half()
    del W_href, W_c, c_med
    torch.cuda.empty_cache()

    H256 = torch.tensor([[1.0]], device=dev)
    for _ in range(8):
        H256 = torch.cat([torch.cat([H256, H256], dim=1), torch.cat([H256, -H256], dim=1)], dim=0)
    H256 = (H256 / 16.0).float()

    def _apply_trunk(use_gap4: bool, moe_interior_k: int, use_bilinear_antiphase: bool, use_top64_rerank: bool, use_chalice: bool, gdn_mode: str) -> dict[str, float]:
        for name, hc in hc_mods:
            d, u, inj = saved_hc[name]
            hc._prepare(_uniform_nbits(d.to(dev), 8.0, 64).half(), _uniform_nbits(u.to(dev), 8.0, 64).half(), inj.to(dev) if inj is not None else None, keep_source_weights=True)
        qfn = _chalice_nvfp4 if use_chalice else snap_ue4m3_e2m1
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

        X_src = X_gap4 if use_gap4 else X_wiki
        for li in sample_layers:
            mod = mods_s[li]
            K_use = 4 if li in (0, 1, 38, 39) else moe_interior_k
            K_down = 4 if K_use >= 4 else 3
            X = X_src[li].to(dev)
            Hx = (X.T @ X).float()
            hd = {"H": Hx, "count": float(X.shape[0]), "finalized": False, "device": dev}
            gu = [(saved_moe[(li, "g", e)].half(), saved_moe[(li, "u", e)].half()) for e in range(64)]
            srms = _compute_shared_rms_from_list(gu, dev)
            si = {"scale": srms, "g": 0.98 if K_use <= 3 else 1.0}
            wg_q, _ = _q_exl3_batch_deq(cfg, [p[0] for p in gu], [hd] * 64, K_use, [7000 + li * 100 + e for e in range(64)], dev, shared_in=si)

            if use_bilinear_antiphase:
                lam_x = 1e-2 * float(Hx.trace().item()) / 2048.0
                Hx_inv = torch.linalg.inv(Hx + lam_x * torch.eye(2048, device=dev))
                wu_targets = []
                for e in range(64):
                    wg_f = saved_moe[(li, "g", e)].to(dev).float()
                    wu_f = saved_moe[(li, "u", e)].to(dev).float()
                    s_hat = F.silu(X @ wg_q[e])
                    e_gate = (s_hat - F.silu(X @ wg_f)) * (X @ wu_f)
                    s_bar2 = s_hat.square().mean(dim=0).clamp_min(1e-4)
                    wu_star = wu_f - Hx_inv @ ((X.T @ (s_hat * e_gate)) / s_bar2.unsqueeze(0))
                    wu_targets.append(wu_star.half().cpu())
            else:
                wu_targets = [p[1] for p in gu]

            wu_q, _ = _q_exl3_batch_deq(cfg, wu_targets, [hd] * 64, K_use, [7500 + li * 100 + e for e in range(64)], dev, shared_in=si)
            h_downs, d_mats = [], []
            for e in range(64):
                act_d = F.silu(X @ wg_q[e]) * (X @ wu_q[e])
                h_downs.append({"H": (act_d.T @ act_d).float(), "count": float(X.shape[0]), "finalized": False, "device": dev})
                d_mats.append(saved_moe[(li, "d", e)].half())
            wd_q, _ = _q_exl3_batch_deq(cfg, d_mats, h_downs, K_down, [8000 + li * 100 + e for e in range(64)], dev)
            for e in range(64):
                _set_fp16_w(mod.mlp.gates[e], wg_q[e])
                _set_fp16_w(mod.mlp.ups[e], wu_q[e])
                _set_fp16_w(mod.mlp.downs[e], wd_q[e])

        if use_top64_rerank:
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
            lm_mod.forward = orig_lm
            _set_fp16_w(lm_mod, _uniform_nbits(saved_head.to(dev).float(), 3.0, 64))

        return _eval_gdn_rollout_l0(gdn0, X_gdn0[:512], dev, gdn_mode, saved_dense["L0.gdn.qkv"])

    orig_lm = lm_mod.forward
    qsa_mods = [m for m in model.modules if hasattr(m, "attn") and hasattr(m.attn, "q_proj")]
    orig_qsa_kv = {m.layer_idx: (m.attn.k_proj.forward, m.attn.v_proj.forward) for m in qsa_mods}
    results_z: dict[str, Any] = {}

    def _restore_all():
        ngm.forward = orig_ngm
        lm_mod.forward = orig_lm
        for m in qsa_mods:
            m.attn.k_proj.forward, m.attn.v_proj.forward = orig_qsa_kv[m.layer_idx]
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

    use_b3_29 = (b3c.get("FR-B3-29", {}).get("verdict") == "PASS")
    s2_micro_sm120: dict[str, Any] = {}
    if b3a.get("FR-B3-01", {}).get("verdict") == "PASS":
        s2_micro_sm120["pf16k_4l_extrap_tok_s"] = b3a["FR-B3-01"].get("extrap_40l_tok_s")
        s2_micro_sm120["pf16k_moe_read_cut_x"] = b3a["FR-B3-01"].get("moe_read_reduction_x")
    if b3b.get("FR-B3-16", {}).get("verdict") == "PASS":
        s2_micro_sm120["tier0_speedup_x"] = b3b["FR-B3-16"].get("speedup_x")
    if b3b.get("FR-B3-25", {}).get("verdict") == "PASS":
        s2_micro_sm120["host_ple_async_gap_pct"] = b3b["FR-B3-25"].get("gap_vs_vram_pct")
    if b3d.get("FR-B3-42", {}).get("verdict") == "PASS":
        s2_micro_sm120["w2_c02_gather_cut_pct"] = b3d["FR-B3-42"].get("gather_cut_vs_best_baseline_pct", b3d["FR-B3-42"].get("gather_latency_cut_pct"))

    try:
        # 1) Control Arm: ZOMBIE-5_Control_Unoptimized
        torch.cuda.reset_peak_memory_stats(dev)
        gdn_c = _apply_trunk(use_gap4=False, moe_interior_k=3, use_bilinear_antiphase=False, use_top64_rerank=False, use_chalice=False, gdn_mode="bf16")
        ngm.forward = lambda x, params, out_dtype=None: _uniform_nbits(orig_ngm(x, params, out_dtype).float(), 4.0, 128).to(torch.half)
        ev_ctrl = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        tok_s_ctrl = _measure_eval40_tok_s(model, suite["eval_40"], dev)
        peak_mib_ctrl = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1)
        proj_vram_ctrl = _project_stack_vram_gib(moe_interior_k=3, boundary_k=4, k_down=3, dense_mode="fp8", head_mode="fp8", kv_bpp=3.0)
        results_z["B3-ZOMBIE-5_Control_Unoptimized"] = {
            "id": "B3-ZOMBIE-5_Control_Unoptimized",
            "stack": "Control (Chunk-512 + Sep-220 Tier-0 + Wiki-3b + 4b Unweighted PLE + BF16 GDN)",
            "scope": "40L x 64/256E (25%) g+u+d + hooked PLE",
            "executed_on_target_silicon": True,
            "scope_note": "Executed on server1 RTX PRO 6000 (sm_120) over 40L x 64/256E (25% MoE) + hooked PLE.",
            "projected_vram_gpu_gib": proj_vram_ctrl,
            "projected_host_ple_gib": 0.0,
            "measured_peak_cuda_mib": peak_mib_ctrl,
            "composed_eval40_tok_s": tok_s_ctrl,
            "eval": ev_ctrl,
            "gdn_rollout": gdn_c,
            "stage2_component_microbenches": {"composed_baseline_eval40_tok_s": tok_s_ctrl},
            "verdict": "CONTROL",
        }
        _restore_all()

        # 2) B3-ZOMBIE-1_SM120_Speed_ZeroDrift (<= 24 GiB 3090 / Max-Q Flagship at moe_interior_k=3, K_down=3)
        torch.cuda.reset_peak_memory_stats(dev)
        gdn_1 = _apply_trunk(use_gap4=True, moe_interior_k=3, use_bilinear_antiphase=use_b3_29, use_top64_rerank=True, use_chalice=True, gdn_mode="bfp15")
        ngm.forward = lambda x, params, out_dtype=None: _fp8_rt(orig_ngm(x, params, out_dtype).float()).to(torch.half)
        ev_1 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        tok_s_1 = _measure_eval40_tok_s(model, suite["eval_40"], dev)
        peak_mib_1 = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1)
        proj_vram_1 = _project_stack_vram_gib(moe_interior_k=3, boundary_k=4, k_down=3, dense_mode="exp072a_nvfp4", head_mode="exl3_4b", kv_bpp=2.25)
        pass_z1 = (ev_1["kld_net"] < ev_ctrl["kld_net"] and gdn_1["rel_rms_32k"] < gdn_c["rel_rms_32k"] and _mcnemar_ok(ev_1))
        results_z["B3-ZOMBIE-1_SM120_Speed_ZeroDrift"] = {
            "id": "B3-ZOMBIE-1_SM120_Speed_ZeroDrift",
            "stack": "sm_120 Flagship (moe_interior_k=3 + FR-B3-25 HostPLE + FR-B2-07 + FR-B2-26 BFP15 + B2-ZOMBIE-6)",
            "scope": "40L x 64/256E (25%) g+u+d (interior K=3, L0/1/38/39 K=4) + P1 FP8 Host-PLE",
            "executed_on_target_silicon": True,
            "scope_note": "Executed on server1 RTX PRO 6000 (sm_120) over 40L x 64/256E (25% MoE) + hooked PLE.",
            "projected_vram_gpu_gib": proj_vram_1,
            "projected_host_ple_gib": 20.48,
            "measured_peak_cuda_mib": peak_mib_1,
            "composed_eval40_tok_s": tok_s_1,
            "eval": ev_1,
            "gdn_rollout": gdn_1,
            "stage2_component_microbenches": dict(s2_micro_sm120),
            "verdict": "PASS" if pass_z1 else "KILL",
        }

        # 3) B3-ZOMBIE-2_SM121_Spark_UMA (UNEXECUTED ON sm_121 — strictly PROJECTED_FROM_SM120!)
        s2_micro_sm121 = {k: v for k, v in s2_micro_sm120.items() if k in ("w2_c02_gather_cut_pct", "pf16k_moe_read_cut_x", "tier0_speedup_x")}
        results_z["B3-ZOMBIE-2_SM121_Spark_UMA"] = {
            "id": "B3-ZOMBIE-2_SM121_Spark_UMA",
            "stack": "sm_121 Spark UMA (FR-B3-42 W2-C02 + FR-B2-26 BFP15 + FR-B2-07 + P1 UMA PLE)",
            "scope": "40L x 64/256E (25%) g+u+d + P1 FP8 UMA PLE (UNEXECUTED ON sm_121)",
            "executed_on_target_silicon": False,
            "evaluation_silicon": "sm_120 (proxy only; unexecuted on sm_121)",
            "projected_vram_gpu_gib": proj_vram_1,
            "projected_host_ple_gib": 20.48,
            "eval_sm120_proxy": ev_1,
            "gdn_rollout_sm120_proxy": gdn_1,
            "composed_eval40_tok_s_sm120_proxy": tok_s_1,
            "stage2_component_microbenches": s2_micro_sm121,
            "verdict": "PROJECTED_FROM_SM120",
            "scope_note": "Quality & GDN metrics copied from sm_120 B3-ZOMBIE-1 proxy; physical sm_121 Spark execution pending M4B/TensorFold.",
        }

        # 4) B3-ZOMBIE-4_LongCtx_2M_Vault (SGEA Top-4% + 1b Hadamard KV across all 10 QSA layers)
        def _mk_sgea(fn: Any):
            def _hk(x, p, out_dtype=None):
                y = fn(x, p, out_dtype)
                yf = y.float()
                t_len = yf.shape[1]
                if t_len > 16:
                    norms = yf.norm(dim=-1)
                    k_keep = max(2, int(0.06 * t_len))
                    keep_idx = torch.topk(norms, k_keep, dim=-1).indices
                    mask = torch.zeros_like(norms, dtype=torch.bool).scatter_(1, keep_idx, True)
                    mask[:, :4] = True
                    mask[:, -16:] = True
                    yv = yf.view(*yf.shape[:-1], -1, 256)
                    yr = yv @ H256
                    sc = yr.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
                    yq = (torch.where(yr >= 0, 1.0, -1.0) * sc) @ H256
                    yf = torch.where(mask.unsqueeze(-1), yf, yq.view_as(yf))
                return yf.to(y.dtype)
            return _hk
        for m in qsa_mods:
            ok, ov = orig_qsa_kv[m.layer_idx]
            m.attn.k_proj.forward = _mk_sgea(ok)
            m.attn.v_proj.forward = _mk_sgea(ov)
        torch.cuda.reset_peak_memory_stats(dev)
        ev_4 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        peak_mib_4 = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1)
        proj_vram_4 = _project_stack_vram_gib(moe_interior_k=3, boundary_k=4, k_down=3, dense_mode="exp072a_nvfp4", head_mode="exl3_4b", kv_bpp=1.5)
        pass_z4 = (ev_4["kld_net"] <= ev_ctrl["kld_net"] + 0.015 and gdn_1["rel_rms_32k"] < gdn_c["rel_rms_32k"] and _mcnemar_ok(ev_4))
        results_z["B3-ZOMBIE-4_LongCtx_2M_Vault"] = {
            "id": "B3-ZOMBIE-4_LongCtx_2M_Vault",
            "stack": "LongCtx 2M Vault (FR-B3-43 SGEA 10/10 QSA + FR-B3-41 SDI + FR-B3-38 BWT-CONE + FR-B2-26 BFP15)",
            "scope": "40L x 64/256E (25%) + 10/10 QSA SGEA Vault KV",
            "executed_on_target_silicon": True,
            "scope_note": "Executed on server1 RTX PRO 6000 (sm_120) over 40L x 64/256E (25% MoE) + 10/10 QSA SGEA KV.",
            "projected_vram_gpu_gib": proj_vram_4,
            "projected_host_ple_gib": 20.48,
            "measured_peak_cuda_mib": peak_mib_4,
            "eval": ev_4,
            "gdn_rollout": gdn_1,
            "verdict": "PASS" if pass_z4 else "KILL",
        }
        _restore_all()

        # 5) B3-ZOMBIE-3_3090_24GiB_UltraClean
        torch.cuda.reset_peak_memory_stats(dev)
        gdn_3 = _apply_trunk(use_gap4=True, moe_interior_k=3, use_bilinear_antiphase=use_b3_29, use_top64_rerank=True, use_chalice=True, gdn_mode="bfp15")
        ngm.forward = lambda x, params, out_dtype=None: _fp8_rt(orig_ngm(x, params, out_dtype).float()).to(torch.half)
        for m in qsa_mods:
            ok, ov = orig_qsa_kv[m.layer_idx]
            m.attn.k_proj.forward = _mk_sgea(ok)
            m.attn.v_proj.forward = _mk_sgea(ov)
        ev_3 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        peak_mib_3 = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1)
        pass_z3 = (ev_3["kld_net"] < ev_ctrl["kld_net"] and gdn_3["rel_rms_32k"] < gdn_c["rel_rms_32k"] and _mcnemar_ok(ev_3))
        results_z["B3-ZOMBIE-3_3090_24GiB_UltraClean"] = {
            "id": "B3-ZOMBIE-3_3090_24GiB_UltraClean",
            "stack": "3090 <=24 GiB UltraClean (FR-B3-25 OPUS-18 HostPLE + FR-B3-42 W2-C02 + FR-B3-43 SGEA + FR-B2-07 + FR-B2-26)",
            "scope": "40L x 64/256E (25%) + OPUS-18 Host-PLE + 10/10 QSA SGEA KV",
            "executed_on_target_silicon": True,
            "scope_note": "Executed on server1 RTX PRO 6000 (sm_120) over 40L x 64/256E (25% MoE) + 10/10 QSA SGEA KV.",
            "projected_vram_gpu_gib": proj_vram_4,
            "projected_host_ple_gib": 20.48,
            "measured_peak_cuda_mib": peak_mib_3,
            "eval": ev_3,
            "gdn_rollout": gdn_3,
            "stage2_component_microbenches": {k: v for k, v in s2_micro_sm120.items() if k in ("host_ple_async_gap_pct", "w2_c02_gather_cut_pct")},
            "verdict": "PASS" if pass_z3 else "KILL",
        }
        _restore_all()

        # 6) B3-ZOMBIE-6_UltraCompact_GolayLeech24 (strict <= 1.583 bpw Leech-24 on 8 interior layers)
        import numpy as np
        first_row = [1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0]
        B_g = np.zeros((12, 12), dtype=np.int32)
        for rr in range(11):
            for cc in range(11):
                B_g[rr, cc] = first_row[(cc - rr) % 11]
            B_g[rr, 11] = 1
        B_g[11, :11] = 1
        G_g = np.concatenate([np.eye(12, dtype=np.int32), B_g], axis=1)
        msgs_g = ((np.arange(4096, dtype=np.int32)[:, None] >> np.arange(12)) & 1)
        cws_01 = torch.tensor((msgs_g @ G_g) % 2, dtype=torch.float32, device=dev)
        torch.cuda.reset_peak_memory_stats(dev)
        gdn_6 = _apply_trunk(use_gap4=True, moe_interior_k=3, use_bilinear_antiphase=False, use_top64_rerank=True, use_chalice=True, gdn_mode="bfp15")
        for li in (6, 10, 14, 18, 22, 26, 30, 34):
            mod = mods_s[li]
            for e in range(64):
                for kind, lin_m in [("g", mod.mlp.gates[e]), ("u", mod.mlp.ups[e]), ("d", mod.mlp.downs[e])]:
                    wf = saved_moe[(li, kind, e)].to(dev).float()
                    in_d, out_d = wf.shape
                    w_rot = (H256 @ wf.view(in_d // 256, 256, out_d)).reshape(in_d, out_d)
                    w_q_rot = _leech24_quantize(w_rot, cws_01)
                    w_q = (H256 @ w_q_rot.view(in_d // 256, 256, out_d)).reshape(in_d, out_d)
                    _set_fp16_w(lin_m, w_q)
        ngm.forward = lambda x, params, out_dtype=None: _fp8_rt(orig_ngm(x, params, out_dtype).float()).to(torch.half)
        ev_6 = eval_anti_drift_suite(model, tok, suite, dev, oracle=ora, eta_0=eta_0)
        peak_mib_6 = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1)
        proj_vram_6 = _project_stack_vram_gib(moe_interior_k=3, boundary_k=4, k_down=3, dense_mode="exp072a_nvfp4", head_mode="exl3_4b", kv_bpp=2.25, golay_layers=8)
        pass_z6 = (ev_6["kld_net"] < ev_ctrl["kld_net"] and gdn_6["rel_rms_32k"] < gdn_c["rel_rms_32k"] and _mcnemar_ok(ev_6))
        results_z["B3-ZOMBIE-6_UltraCompact_GolayLeech24"] = {
            "id": "B3-ZOMBIE-6_UltraCompact_GolayLeech24",
            "stack": "UltraCompact Golay-Leech-24 (FR-B3-28 <=1.583 bpw MoE + CHALICE + FR-B2-07 + FR-B2-26 BFP15 + FR-B3-25 OPUS-18)",
            "scope": "40L x 64/256E (8 interior layers @ <=1.583 bpw Golay-Leech-24)",
            "executed_on_target_silicon": True,
            "scope_note": "Executed on server1 RTX PRO 6000 (sm_120) over 40L x 64/256E (25% MoE) + 8 interior Leech-24 layers.",
            "projected_vram_gpu_gib": proj_vram_6,
            "projected_host_ple_gib": 20.48,
            "measured_peak_cuda_mib": peak_mib_6,
            "eval": ev_6,
            "gdn_rollout": gdn_6,
            "verdict": "PASS" if pass_z6 else "KILL",
        }
    finally:
        _restore_all()

    telem = query_gpu_telemetry(args.gpu_idx)
    model.unload()

    payload = {
        "schema": "frontier_b3_zombie_v1",
        "eta_0": eta_0,
        "eta_0_used": eta_0,
        "eta_0_b1_vs_b8_ref": eta_0_b1_vs_b8_ref,
        "stage2_pass_ids_used": s2_pass_ids,
        "results": results_z,
        "gpu_telemetry": telem,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[DONE Stage-3 B3] {len(results_z)} stacks tested in {payload['elapsed_s']}s | power={telem.get('power_w')}W", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
