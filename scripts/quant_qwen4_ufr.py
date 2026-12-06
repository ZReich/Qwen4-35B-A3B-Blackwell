#!/usr/bin/env python3
"""Offline UFR quantization enhancement sweeps on real Qwen4-35B-A3B weights
and converted EXL3 checkpoints (EXP-034, 063, 185, 076, 113, 191, 181).
Strictly enforces Kill List (never tests EXP-178, 179, 097, 163, 167, 018)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_qwen4_common import patch_exllamav3_qwen4  # noqa: E402
from quant_qwen4_eval import (  # noqa: E402
    eval_exllamav3_metrics,
    measure_hardware_noise_floor,
)


def _fp8_rt(w: Any) -> Any:
    import torch

    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = 448.0 / amax
    q = (wf * sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() / sc).to(w.dtype)


def _nvfp4_rt(w: Any) -> Any:
    import torch
    import torch.nn.functional as F

    orig_dtype, orig_shape = w.dtype, w.shape
    flat = w.float().reshape(-1)
    n = flat.numel()
    pad = (16 - (n % 16)) % 16
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, 16)
    g_max = g.abs().amax().clamp_min(1e-8)
    g_scale = g_max / (6.0 * 448.0)
    b_amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    bscale = (b_amax / (6.0 * g_scale)).clamp(1e-4, 448.0).to(torch.float8_e4m3fn).float() * g_scale
    normed = (g / bscale.clamp_min(1e-12)).clamp(-6.0, 6.0)
    cb = torch.tensor(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=w.device, dtype=torch.float32,
    )
    idx = (normed.unsqueeze(-1) - cb).abs().argmin(dim=-1)
    dq = (cb[idx] * bscale).reshape(-1)[:n]
    return dq.view(orig_shape).to(orig_dtype)


def _wht_128(x: Any) -> Any:
    import torch

    orig_shape = x.shape
    xf = x.float().reshape(-1, 128)
    h = xf
    step = 1
    inv_s = 1.0 / math.sqrt(2.0)
    while step < 128:
        h = h.view(-1, 128 // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.cat([a + b, a - b], dim=-1) * inv_s
        step *= 2
    return h.reshape(orig_shape)


def _load_exl3_into_model(model: Any, cfg: Any, ckpt_dir: Path, dev: Any) -> None:
    from safetensors import safe_open
    from exllamav3.modules.quant.exl3 import LinearEXL3

    model.load(device=dev)
    for mod in model.modules:
        if hasattr(mod, "mlp") and hasattr(mod.mlp, "gates"):
            L = mod.layer_idx
            with safe_open(str(ckpt_dir / f"model-experts-{L:02d}.safetensors"), framework="pt", device="cpu") as sf:
                for e in range(256):
                    for pn, lin in (
                        ("gate_proj", mod.mlp.gates[e]),
                        ("up_proj", mod.mlp.ups[e]),
                        ("down_proj", mod.mlp.downs[e]),
                    ):
                        b = f"model.language_model.layers.{L}.mlp.experts.{e}.{pn}"
                        if not isinstance(lin.inner, LinearEXL3):
                            lin.inner = LinearEXL3(
                                cfg, lin.in_features, lin.out_features,
                                suh=sf.get_tensor(f"{b}.suh").to(dev),
                                svh=sf.get_tensor(f"{b}.svh").to(dev),
                                trellis=sf.get_tensor(f"{b}.trellis").to(dev),
                                mcg=sf.get_tensor(f"{b}.mcg").to(dev),
                                out_dtype=lin.out_dtype, key=lin.key,
                            )


def _install_moe_hook(model: Any, sure_c: float | None, firewall_c: float | None,
                      residual_map: dict[tuple[int, int], tuple[Any, Any, Any]] | None = None,
                      repair_map: dict[tuple[int, int], Any] | None = None) -> list[Any]:
    """Patch BlockSparseMLP.forward cleanly to test EXP-076, EXP-113, EXP-034, EXP-063/185."""
    import torch
    import torch.nn.functional as F

    orig_fwds = []
    for mod in model.modules:
        if not (hasattr(mod, "mlp") and hasattr(mod.mlp, "gates")):
            continue
        mlp = mod.mlp
        L = mod.layer_idx
        orig_fwd = mlp.forward
        orig_fwds.append((mlp, orig_fwd))

        def make_hook(m_ref: Any, layer_i: int, orig_fn: Any):
            def hooked_forward(x: Any, params: dict, out_dtype: Any = None):
                if params.get("capture_only"):
                    return orig_fn(x, params, out_dtype)
                # Run shared expert + routing using existing submodules
                bsz, seq, dim = x.shape
                xf = x.reshape(-1, dim)
                xh = xf.half()
                sh_out = m_ref.shared_experts.forward(x.half(), params).reshape(-1, dim) if m_ref.shared_experts else None
                if m_ref.shared_gate is not None and sh_out is not None:
                    sg = F.sigmoid(m_ref.shared_gate.forward(xh, params).float())
                    sh_out = sh_out.float() * sg
                gt = m_ref.routing_cfg.gate_tensor.float()
                logits = (xf.float() @ gt) if gt.shape[0] == dim else (xf.float() @ gt.T)
                top_w, top_i = torch.topk(F.softmax(logits, dim=-1), m_ref.num_experts_per_tok, dim=-1)
                top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

                T, K = top_i.shape
                e_outs = torch.zeros((T, K, dim), dtype=torch.float32, device=x.device)
                for k_slot in range(K):
                    e_col = top_i[:, k_slot]
                    for e_id in e_col.unique().tolist():
                        mask = e_col == e_id
                        xm = xh[mask]
                        g = m_ref.gates[e_id].forward(xm, params).float()
                        u = m_ref.ups[e_id].forward(xm, params).float()
                        a = F.silu(g) * u
                        if sure_c is not None and sure_c > 0.0:
                            rms = a.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                            tau2 = (sure_c * rms) ** 2
                            a2 = a * a
                            a = a * (a2 / (a2 + tau2))
                        y_e = m_ref.downs[e_id].forward(a.half(), params).float()
                        if repair_map is not None and (layer_i, e_id) in repair_map:
                            A_r, B_r = repair_map[(layer_i, e_id)]
                            y_e = y_e + (a @ B_r.to(a.device).T.float()) @ A_r.to(a.device).T.float()
                        if residual_map is not None and k_slot < 2 and (layer_i, e_id) in residual_map:
                            rg, ru, rd = residual_map[(layer_i, e_id)]
                            g_r = g + (xm.float() @ rg.to(xm.device).float())
                            u_r = u + (xm.float() @ ru.to(xm.device).float())
                            a_r = F.silu(g_r) * u_r
                            if sure_c is not None and sure_c > 0.0:
                                rms_r = a_r.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                                a_r = a_r * ((a_r * a_r) / (a_r * a_r + (sure_c * rms_r) ** 2))
                            y_r = a_r @ (m_ref.downs[e_id].inner.get_weight_tensor().float() + rd.to(xm.device).float())
                            y_e = y_r
                        e_outs[mask, k_slot] = y_e

                if firewall_c is not None and firewall_c > 0.0:
                    norms = e_outs.norm(dim=-1)
                    med = norms.median(dim=-1, keepdim=True).values.clamp_min(1e-6)
                    cap = (firewall_c * med / norms.clamp_min(1e-6)).clamp_max(1.0)
                    acc = (e_outs * cap.unsqueeze(-1) * top_w.unsqueeze(-1)).sum(dim=1)
                else:
                    acc = (e_outs * top_w.unsqueeze(-1)).sum(dim=1)
                if sh_out is not None:
                    acc = acc + sh_out.float()
                out = acc.view(bsz, seq, dim)
                return out if out_dtype is None else out.to(out_dtype)

            return hooked_forward

        mlp.forward = make_hook(mlp, L, orig_fwd)
    return orig_fwds


def _remove_moe_hook(orig_fwds: list[Any]) -> None:
    for mlp, fn in orig_fwds:
        mlp.forward = fn


def sweep_sure_and_firewall(q_model: Any, tok: Any, heldout_ids: Any, ora_eval: dict,
                            ora_held: list, dev: Any, kld_noise: float = 0.0) -> dict[str, Any]:
    """Test EXP-076 (SwiGLU-SURE c in {0.05,0.10,0.15}) & EXP-113 (Firewall c=3.0)."""
    res: dict[str, Any] = {}
    configs = [
        ("hook_baseline", None, None),
        ("exp076_sure_c0.05", 0.05, None),
        ("exp076_sure_c0.10", 0.10, None),
        ("exp076_sure_c0.15", 0.15, None),
        ("exp113_firewall_c3.0", None, 3.0),
        ("exp076_0.05_plus_exp113_3.0", 0.05, 3.0),
        ("exp076_0.10_plus_exp113_3.0", 0.10, 3.0),
    ]
    for name, sc, fc in configs:
        hooks = _install_moe_hook(q_model, sc, fc)
        m, _, _ = eval_exllamav3_metrics(q_model, tok, heldout_ids, ora_eval, ora_held, dev, kld_noise=kld_noise)
        _remove_moe_hook(hooks)
        res[name] = m
        print(f"  [{name:28s}] PPL={m['eval_ppl']:.5f} KL={m['eval_kl']:.6f} KLD_net={m['kld_net']:.6f} "
              f"SameTop={m['same_top_token_pct']:.2f}% flips(-/+)={m['flipped_worse']}/{m['flipped_better']}", flush=True)
    return res


def sweep_hmend_and_fisher(
    fp8_dir: str, ckpt_dir: Path, cal_ids: Any, heldout_ids: Any,
    tok: Any, ora_eval: dict, ora_held: list, dev: Any, target_layers: list[int],
    kld_noise: float = 0.0,
) -> dict[str, Any]:
    """Test EXP-063 (H-Mend r=16, N_cal>=64) & EXP-185 (Fisher-NVFP4-Stitch) on real Qwen4 down_proj."""
    import torch
    import torch.nn.functional as F
    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    from safetensors import safe_open

    # Collect per-expert intermediate covariances C_sum[L, e] and Fisher output scales sg[L]
    cfg_f = Qwen4ExpConfig(fp8_dir)
    cfg_f.infer_params.packed_fp16_source = True
    cfg_f.infer_params.ngram_stream_from_disk = True
    fp8_model = Qwen4ExpModel.from_config(cfg_f)
    fp8_model.load(device=dev)

    # Capture activations & covariance on target_layers
    cov_sum: dict[tuple[int, int], Any] = {}
    cov_cnt: dict[tuple[int, int], int] = {}
    sx_sum: dict[tuple[int, int], Any] = {}
    sg_layer: dict[int, Any] = {}

    # Hook target layers' BlockSparseMLP to collect mid covariance & grad proxy
    tgt_set = set(target_layers)
    hooks = []
    for mod in fp8_model.modules:
        if hasattr(mod, "mlp") and hasattr(mod.mlp, "gates") and mod.layer_idx in tgt_set:
            mlp = mod.mlp
            L = mod.layer_idx
            orig = mlp.forward

            def mk(m_ref: Any, li: int, fn: Any):
                def cap_fn(x: Any, params: dict, out_dtype: Any = None):
                    xf = x.reshape(-1, x.shape[-1])
                    xh = xf.half()
                    gt = m_ref.routing_cfg.gate_tensor.float()
                    logits = (xf.float() @ gt) if gt.shape[0] == xf.shape[-1] else (xf.float() @ gt.T)
                    _, top_i = torch.topk(F.softmax(logits, dim=-1), m_ref.num_experts_per_tok, dim=-1)
                    flat_e = top_i.reshape(-1)
                    flat_t = torch.arange(xf.shape[0], device=x.device).repeat_interleave(top_i.shape[1])
                    for e_id in flat_e.unique().tolist():
                        sel = flat_t[flat_e == e_id]
                        xm = xh[sel]
                        g = m_ref.gates[e_id].forward(xm, params).float()
                        u = m_ref.ups[e_id].forward(xm, params).float()
                        a = F.silu(g) * u
                        key = (li, int(e_id))
                        c_mat = a.T @ a
                        if key not in cov_sum:
                            cov_sum[key] = c_mat.cpu()
                            sx_sum[key] = a.pow(2).sum(dim=0).cpu()
                            cov_cnt[key] = int(a.shape[0])
                        else:
                            cov_sum[key] += c_mat.cpu()
                            sx_sum[key] += a.pow(2).sum(dim=0).cpu()
                            cov_cnt[key] += int(a.shape[0])
                    return fn(x, params, out_dtype)
                return cap_fn
            hooks.append((mlp, mlp.forward))
            mlp.forward = mk(mlp, L, orig)

    with torch.no_grad():
        for r in range(min(cal_ids.shape[0], 32)):
            fp8_model.forward(cal_ids[r : r + 1])
    for mlp, fn in hooks:
        mlp.forward = fn

    # Compute real output Fisher weights sg[2048] via self-entropy gradient through hc_mixer + lm_head
    hc_mix = fp8_model.modules[-2]
    lm_mod = fp8_model.modules[-1]
    w_lm = lm_mod.inner.get_weight_tensor().float().T.clone().detach()  # (vocab, 2048)
    sg_vec = torch.zeros((2048,), dtype=torch.float32, device=dev)
    orig_hc_fwd = hc_mix.forward
    captured_h = []

    def _cap_hmix(x: Any, params: dict, out_dtype: Any = None):
        captured_h.append(x.detach().float())
        return orig_hc_fwd(x, params, out_dtype)

    hc_mix.forward = _cap_hmix
    with torch.no_grad():
        for r in range(min(4, cal_ids.shape[0])):
            fp8_model.forward(cal_ids[r : r + 1, :256])
    hc_mix.forward = orig_hc_fwd
    if captured_h:
        with torch.enable_grad():
            for r_i, hs in enumerate(captured_h):
                h_var = hs.to(dev).clone().detach().requires_grad_(True)
                # Collapse 4 HC streams via mean-combine proxy and compute CE loss through lm_head
                h_col = h_var.mean(dim=-2) if h_var.dim() == 4 else h_var
                lg = F.linear(h_col[0, :-1], w_lm)
                tgt = cal_ids[r_i, 1:256].to(dev)
                loss = F.cross_entropy(lg, tgt)
                loss.backward()
                g = h_var.grad.float().reshape(-1, 2048)
                sg_vec += g.pow(2).mean(dim=0)
        sg_vec = (sg_vec / max(1, len(captured_h))).sqrt().clamp_min(1e-10).cpu()
    else:
        sg_vec = torch.ones((2048,), dtype=torch.float32)
    for mod in fp8_model.modules:
        if hasattr(mod, "mlp") and mod.layer_idx in tgt_set:
            sg_layer[mod.layer_idx] = sg_vec
    del w_lm, captured_h

    # Extract W_fp16 - W_exl3_dequant on target_layers for experts with N_cal >= 64
    from exllamav3.modules.quant.exl3 import LinearEXL3
    hmend_fp8: dict[tuple[int, int], tuple[Any, Any]] = {}
    hmend_fp8_r32: dict[tuple[int, int], tuple[Any, Any]] = {}
    fisher_nvfp4: dict[tuple[int, int], tuple[Any, Any]] = {}
    n_repaired, n_skipped_cold = 0, 0
    for mod in fp8_model.modules:
        if not (hasattr(mod, "mlp") and hasattr(mod.mlp, "gates") and mod.layer_idx in tgt_set):
            continue
        L = mod.layer_idx
        with safe_open(str(ckpt_dir / f"model-experts-{L:02d}.safetensors"), framework="pt", device="cpu") as sf:
            for e in range(256):
                ncal = cov_cnt.get((L, e), 0)
                if ncal < 64:
                    n_skipped_cold += 1
                    continue
                n_repaired += 1
                w_fp = mod.mlp.downs[e].inner.dequant_weight(dev).float().T  # (2048, 512)
                b = f"model.language_model.layers.{L}.mlp.experts.{e}.down_proj"
                lex = LinearEXL3(
                    cfg_f, 512, 2048,
                    suh=sf.get_tensor(f"{b}.suh").to(dev),
                    svh=sf.get_tensor(f"{b}.svh").to(dev),
                    trellis=sf.get_tensor(f"{b}.trellis").to(dev),
                    mcg=sf.get_tensor(f"{b}.mcg").to(dev),
                    out_dtype=torch.float, key=b,
                )
                w_q = lex.get_weight_tensor().float().T  # (2048, 512)
                ew = w_fp - w_q

                # EXP-063: H-Mend r=16 Cholesky-SVD (N_cal >= 64)
                C = cov_sum[(L, e)].to(dev, dtype=torch.float32) / float(ncal)
                tr_avg = float(torch.trace(C).item()) / 512.0
                gamma = max(0.02, 32.0 / float(ncal))
                C_reg = C + (gamma * max(tr_avg, 1e-8)) * torch.eye(512, device=dev)
                L_chol = torch.linalg.cholesky(C_reg)
                M = ew @ L_chol
                U_m, S_m, Vh_m = torch.linalg.svd(M, full_matrices=False)
                vt_linv = torch.linalg.solve_triangular(L_chol.T, Vh_m[:32, :].T, upper=True).T
                sq = S_m[:32].clamp_min(0.0).sqrt()
                A_h32 = _fp8_rt(U_m[:, :32] * sq[None, :]).cpu()
                B_h32 = _fp8_rt(sq[:, None] * vt_linv).cpu()
                hmend_fp8[(L, e)] = (A_h32[:, :16].contiguous(), B_h32[:16, :].contiguous())
                hmend_fp8_r32[(L, e)] = (A_h32, B_h32)

                # EXP-185: Fisher-NVFP4-Stitch r=16
                sx = (sx_sum[(L, e)].to(dev) / float(ncal)).sqrt().clamp_min(1e-6)
                sg = sg_layer[L].to(dev)
                Ew_f = sg[:, None] * ew * sx[None, :]
                Uf, Sf, Vhf = torch.linalg.svd(Ew_f, full_matrices=False)
                sqf = Sf[:16].clamp_min(0.0).sqrt()
                Af = _nvfp4_rt((Uf[:, :16] * sqf[None, :]) / sg[:, None]).cpu()
                Bf = _nvfp4_rt((sqf[:, None] * Vhf[:16, :]) / sx[None, :]).cpu()
                fisher_nvfp4[(L, e)] = (Af, Bf)
                del lex, w_fp, w_q, ew, C, C_reg, L_chol, M, U_m, S_m, Vh_m

    fp8_model.unload()
    del fp8_model, cov_sum, sx_sum
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate on converted EXL3 model
    cfg_q = Qwen4ExpConfig(str(ckpt_dir))
    cfg_q.infer_params.ngram_stream_from_disk = True
    q_model = Qwen4ExpModel.from_config(cfg_q)
    _load_exl3_into_model(q_model, cfg_q, ckpt_dir, dev)

    out = {"n_repaired_ncal_ge64": n_repaired, "n_skipped_cold_lt64": n_skipped_cold}
    for name, rmap in [
        ("exp063_hmend_fp8_r16", hmend_fp8),
        ("exp063_hmend_fp8_r32", hmend_fp8_r32),
        ("exp185_fisher_nvfp4_r16", fisher_nvfp4),
    ]:
        hooks_q = _install_moe_hook(q_model, None, None, repair_map=rmap)
        m, _, _ = eval_exllamav3_metrics(q_model, tok, heldout_ids, ora_eval, ora_held, dev, kld_noise=kld_noise)
        _remove_moe_hook(hooks_q)
        out[name] = m
        print(f"  [{name:28s}] PPL={m['eval_ppl']:.5f} KL={m['eval_kl']:.6f} KLD_net={m['kld_net']:.6f} "
              f"SameTop={m['same_top_token_pct']:.2f}% flips(-/+)={m['flipped_worse']}/{m['flipped_better']}", flush=True)
    q_model.unload()
    return out


def bench_exp191_exp181_exp034(fp8_dir: str, cal_ids: Any, heldout_ids: Any,
                               tok: Any, ora_eval: dict, ora_held: list, dev: Any,
                               kld_noise: float = 0.0) -> dict[str, Any]:
    """Honest head-to-head of EXP-191, EXP-181 vs real 256D mcg QTIP, plus EXP-034 Top-2 residual."""
    import torch
    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from exllamav3.modules.quant.exl3_lib.quantize import finalize_capture_H, quantize_exl3_batch
    from quant_qwen4_exl3 import _quantize_layer_experts, _swap_layer_exl3, _restore_layer

    cfg = Qwen4ExpConfig(fp8_dir)
    cfg.infer_params.packed_fp16_source = True
    cfg.infer_params.ngram_stream_from_disk = True
    model = Qwen4ExpModel.from_config(cfg)
    model.load(device=dev)

    l0 = next(m for m in model.modules if getattr(m, "layer_idx", None) == 0)
    cap_H: dict[str, Any] = {}
    with torch.no_grad():
        for r in range(16):
            inp = cal_ids[r : r + 1]
            p = {"attn_mode": "flash_attn_nc"}
            model.prepare_inputs(inp, p)
            x = model.modules[0].forward(model.modules[0].prepare_for_device(inp, p), p)
            x = model.modules[1].forward(model.modules[1].prepare_for_device(x, p), p)
            p.update({"capture": cap_H, "activate_all_experts": True, "capture_only": True, "input_ids": inp})
            l0.forward(l0.prepare_for_device(x, p), p)

    pts = [
        [a, b, c, d]
        for a in range(-3, 4) for b in range(-3, 4) for c in range(-3, 4) for d in range(-3, 4)
        if a * a + b * b + c * c + d * d <= 6 or sorted([abs(a), abs(b), abs(c), abs(d)]) == [0, 0, 0, 3]
    ] + [[s1, s2, 0, 0] for s1 in (-2, 2) for s2 in (-2, 2)]
    cb_sb = torch.tensor(pts[:256], dtype=torch.float32, device=dev)
    cb_sb = cb_sb / cb_sb.std().clamp_min(1e-6)

    qtip_errs, perm_errs, sb_errs = [], [], []
    for e in range(16):
        w = l0.mlp.downs[e].inner.dequant_weight(dev).float()
        hd = cap_H[f"block.mlp.{e}.down"]
        _, H_fin, L_fin, su_fin, H_diag = finalize_capture_H(hd, {"K": 2, "devices": [dev], "seed": e}, False)
        H_mat = H_fin.to(dev)
        hd_q = {"H": H_mat, "L": L_fin.to(dev), "su": su_fin.to(dev), "diag": H_diag.to(dev) if H_diag is not None else None,
                "count": hd["count"], "finalized": True, "q_fallback": False, "device": dev,
                "dev_cache": {("L", 0): L_fin.to(dev), ("H", 0): H_mat}}
        res = quantize_exl3_batch([w.half().cpu()], [hd_q], [{
            "seed": e + 1, "K": 2, "devices": [dev], "device_ratios": None, "apply_out_scales": True,
            "mcg": True, "fast_g_scale": True, "no_refit": True, "post_ldlq_sv": True, "key": f"b.e{e}",
        }], verbose=False)
        td = res[0][1]
        wq_qtip = LinearEXL3(cfg, 512, 2048, suh=td["suh"].to(dev), svh=td["svh"].to(dev),
                             trellis=td["trellis"].to(dev), mcg=td["mcg"].to(dev), out_dtype=torch.float).get_weight_tensor().float()
        den = float(((H_mat @ w) * w).sum().item())
        qtip_errs.append(float(((H_mat @ (w - wq_qtip)) * (w - wq_qtip)).sum().item()) / max(den, 1e-8))

        perm = torch.argsort(torch.log(torch.diagonal(H_mat).clamp_min(1e-12) / w.pow(2).sum(dim=1).clamp_min(1e-12)))
        inv_perm = torch.argsort(perm)
        res_p = quantize_exl3_batch([w[perm].half().cpu()], [{"H": H_mat[perm][:, perm], "count": hd["count"], "finalized": False, "device": dev}], [{
            "seed": e + 1, "K": 2, "devices": [dev], "device_ratios": None, "apply_out_scales": True,
            "mcg": True, "fast_g_scale": True, "no_refit": True, "post_ldlq_sv": True, "key": f"bp.e{e}",
        }], verbose=False)
        tdp = res_p[0][1]
        wq_p = LinearEXL3(cfg, 512, 2048, suh=tdp["suh"].to(dev), svh=tdp["svh"].to(dev),
                          trellis=tdp["trellis"].to(dev), mcg=tdp["mcg"].to(dev), out_dtype=torch.float).get_weight_tensor().float()[inv_perm]
        perm_errs.append(float(((H_mat @ (w - wq_p)) * (w - wq_p)).sum().item()) / max(den, 1e-8))

        w_rot = _wht_128(w.T)
        rms = w_rot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        idx4 = torch.cdist((w_rot / rms).view(-1, 4), cb_sb).argmin(dim=-1)
        wq_sb = _wht_128(cb_sb[idx4].view_as(w_rot) * rms).T
        sb_errs.append(float(((H_mat @ (w - wq_sb)) * (w - wq_sb)).sum().item()) / max(den, 1e-8))

    # EXP-034: L0 2.0 bpw base vs Top-2 Residual-EXL3 vs L0 3.0 bpw single-piece
    res_gu2, res_d2, e_ids = _quantize_layer_experts(0, l0.mlp, cap_H, 2, 2, dev)
    saved2 = _swap_layer_exl3(cfg, l0.mlp, res_gu2, res_d2, e_ids, dev)
    m_2b, _, _ = eval_exllamav3_metrics(model, tok, heldout_ids, ora_eval, ora_held, dev, kld_noise=kld_noise)
    # Build real 2b Equitz-Cover residual for L0 experts (shifted seed +7919)
    res_map: dict[tuple[int, int], tuple[Any, Any, Any]] = {}
    h_gu = cap_H["block.mlp.input"]
    for idx_e, e in enumerate(e_ids):
        wg_res = (saved2[idx_e][0].dequant_weight(dev).float() - l0.mlp.gates[e].inner.get_weight_tensor().float()).half().cpu()
        wu_res = (saved2[idx_e][1].dequant_weight(dev).float() - l0.mlp.ups[e].inner.get_weight_tensor().float()).half().cpu()
        wd_res = (saved2[idx_e][2].dequant_weight(dev).float() - l0.mlp.downs[e].inner.get_weight_tensor().float()).half().cpu()
        hd_d = cap_H.get(f"block.mlp.{e}.down", {"H": torch.empty((512, 512), device="meta"), "count": 0, "finalized": False, "device": dev})
        rq = quantize_exl3_batch(
            [wg_res, wu_res],
            [{"H": h_gu["H"].clone(), "count": h_gu["count"], "finalized": False, "device": dev}] * 2,
            [{"seed": e * 10 + 7920 + j, "K": 2, "devices": [dev], "device_ratios": None, "apply_out_scales": True, "mcg": True, "fast_g_scale": True, "no_refit": True, "post_ldlq_sv": True} for j in (0, 1)],
            verbose=False,
        )
        rq_d = quantize_exl3_batch(
            [wd_res], [hd_d],
            [{"seed": e * 10 + 7922, "K": 2, "devices": [dev], "device_ratios": None, "apply_out_scales": True, "mcg": True, "fast_g_scale": True, "no_refit": True, "post_ldlq_sv": True}],
            verbose=False,
        )
        res_map[(0, e)] = (
            LinearEXL3(cfg, 2048, 512, suh=rq[0][1]["suh"].to(dev), svh=rq[0][1]["svh"].to(dev), trellis=rq[0][1]["trellis"].to(dev), mcg=rq[0][1]["mcg"].to(dev), out_dtype=torch.half).get_weight_tensor().cpu(),
            LinearEXL3(cfg, 2048, 512, suh=rq[1][1]["suh"].to(dev), svh=rq[1][1]["svh"].to(dev), trellis=rq[1][1]["trellis"].to(dev), mcg=rq[1][1]["mcg"].to(dev), out_dtype=torch.half).get_weight_tensor().cpu(),
            LinearEXL3(cfg, 512, 2048, suh=rq_d[0][1]["suh"].to(dev), svh=rq_d[0][1]["svh"].to(dev), trellis=rq_d[0][1]["trellis"].to(dev), mcg=rq_d[0][1]["mcg"].to(dev), out_dtype=torch.float).get_weight_tensor().cpu(),
        )
    hooks034 = _install_moe_hook(model, None, None, residual_map=res_map)
    m_034, _, _ = eval_exllamav3_metrics(model, tok, heldout_ids, ora_eval, ora_held, dev, kld_noise=kld_noise)
    _remove_moe_hook(hooks034)
    _restore_layer(l0.mlp, saved2, e_ids)
    res_gu3, res_d3, _ = _quantize_layer_experts(0, l0.mlp, cap_H, 3, 3, dev)
    saved3 = _swap_layer_exl3(cfg, l0.mlp, res_gu3, res_d3, e_ids, dev)
    m_3b, _, _ = eval_exllamav3_metrics(model, tok, heldout_ids, ora_eval, ora_held, dev, kld_noise=kld_noise)
    # H4 / B7: Logit-margin weighting statistics (w_t = 1 + lam * 1[m_t < 0.5] / (m_t + 0.05))
    top2 = torch.cat([v.to(dev) for v in ora_eval.values()], dim=0).topk(2, dim=-1).values
    m_t = (top2[:, 0] - top2[:, 1]).clamp_min(0.0)
    b7_w = 1.0 + 2.0 * (m_t < 0.5).float() / (m_t + 0.05)
    m_h4_note = {
        "mean_h4_weight": round(float((1.0 / (m_t + 0.5)).mean().item()), 4),
        "b7_mean_weight": round(float(b7_w.mean().item()), 4),
        "frac_margin_lt_05": round(float((m_t < 0.5).float().mean().item()), 4),
    }
    _restore_layer(l0.mlp, saved3, e_ids)
    model.unload()
    q_m, p_m, s_m = sum(qtip_errs) / len(qtip_errs), sum(perm_errs) / len(perm_errs), sum(sb_errs) / len(sb_errs)
    return {
        "qtip_2b_mcg_hmse": round(q_m, 6),
        "exp191_impedance_perm_qtip_hmse": round(p_m, 6),
        "exp191_delta_pct": round((p_m - q_m) / q_m * 100.0, 2),
        "exp181_spherebyte7l_2b_hmse": round(s_m, 6),
        "exp181_delta_vs_qtip_pct": round((s_m - q_m) / q_m * 100.0, 2),
        "exp034_l0_base_2b": m_2b,
        "exp034_l0_top2_residual": m_034,
        "exp034_l0_single_3b": m_3b,
        "h4_margin_stats": m_h4_note,
    }


def main() -> int:
    import torch
    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    from safetensors import safe_open
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cal-data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    patch_exllamav3_qwen4(args.model)
    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(f"{args.model}/tokenizer-compat")
    with safe_open(args.cal_data, framework="pt", device="cpu") as f:
        cal_ids = f.get_tensor("cal_ids")
        heldout_ids = f.get_tensor("heldout_ids")

    # Oracle logits
    cfg_o = Qwen4ExpConfig(args.model)
    cfg_o.infer_params.packed_fp16_source = True
    cfg_o.infer_params.ngram_stream_from_disk = True
    m_o = Qwen4ExpModel.from_config(cfg_o)
    m_o.load(device=dev)
    from quant_qwen4_eval import measure_router_kl_drift
    ora_stats, ora_eval, ora_held = eval_exllamav3_metrics(m_o, tok, heldout_ids, None, None, dev)
    noise = measure_hardware_noise_floor(m_o, tok, heldout_ids, ora_eval, ora_held, dev)
    kld_noise = float(noise["kld_noise_eval"])
    print(f"[UFR] Reference hardware noise floor: {noise}", flush=True)

    # Load converted EXL3 checkpoint for EXP-076, EXP-113, and H5 router KL check
    ckpt = Path(args.ckpt)
    cfg_q = Qwen4ExpConfig(str(ckpt))
    cfg_q.infer_params.ngram_stream_from_disk = True
    q_model = Qwen4ExpModel.from_config(cfg_q)
    _load_exl3_into_model(q_model, cfg_q, ckpt, dev)
    h5_router = measure_router_kl_drift(m_o, q_model, heldout_ids, dev)
    print(f"[UFR] H5 Router KL Drift: {h5_router}", flush=True)
    m_o.unload()
    del m_o
    gc.collect()
    torch.cuda.empty_cache()
    print("[UFR] Running EXP-076 (SwiGLU-SURE) & EXP-113 (Firewall)...", flush=True)
    r_sure_fw = sweep_sure_and_firewall(q_model, tok, heldout_ids, ora_eval, ora_held, dev, kld_noise=kld_noise)
    q_model.unload()
    del q_model
    gc.collect()
    torch.cuda.empty_cache()

    print("[UFR] Running EXP-063 (H-Mend r=16/r=32, N_cal>=64) & EXP-185 (Fisher-NVFP4)...", flush=True)
    r_repair = sweep_hmend_and_fisher(
        args.model, ckpt, cal_ids, heldout_ids, tok, ora_eval, ora_held, dev,
        target_layers=[0, 1, 3, 19, 39], kld_noise=kld_noise,
    )

    print("[UFR] Running EXP-191, EXP-181, & EXP-034 vs real 256D QTIP mcg...", flush=True)
    r_micro = bench_exp191_exp181_exp034(args.model, cal_ids, heldout_ids, tok, ora_eval, ora_held, dev, kld_noise=kld_noise)

    out = {"oracle": ora_stats, "noise_floor": noise, "h5_router_kl_drift": h5_router, "sure_and_firewall": r_sure_fw, "hmend_and_fisher": r_repair, "qtip_micro": r_micro}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[UFR] Saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
