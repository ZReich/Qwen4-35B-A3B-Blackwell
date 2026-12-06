#!/usr/bin/env python3
"""Pure math helpers and GDN frontier kill-tests (NEON-06, NEON-22, NEON-25, OPUS-12)."""
from __future__ import annotations

from typing import Any


def quantize_bfp15_block32(x: Any) -> Any:
    """NEON-22 BFP15-64B: block-32 shared E8 exp + 15-bit signed mantissa (64B/32 floats)."""
    import torch

    orig_shape = x.shape
    flat = x.float().reshape(-1, 32)
    amax = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    exp = torch.ceil(torch.log2(amax))
    scale = torch.pow(2.0, exp - 14.0)
    q = torch.round(flat / scale).clamp(-16384.0, 16383.0) * scale
    return q.reshape(orig_shape)


def snap_ue4m3_e2m1(w: Any, block_size: int = 16) -> Any:
    """NEON-25: Snap weights per-16 micro-block to UE4M3 scale * signed E2M1 {0..6}."""
    import torch

    e2m1 = torch.tensor(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32, device=w.device,
    )
    orig = w.shape
    flat = w.float().reshape(-1, block_size)
    blk_max = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    s = (blk_max / 6.0).to(torch.float8_e4m3fn).float().clamp(min=1e-8)
    normed = flat / s
    idx = torch.argmin((normed.unsqueeze(-1) - e2m1).abs(), dim=-1)
    return (e2m1[idx] * s).reshape(orig)


def signed_match_512(a: Any, b: Any, iters: int = 12) -> tuple[Any, Any]:
    """NEON-09: Signed greedy + 2-opt 512x512 matching maximizing tr(S Pi A B^T)."""
    import torch

    sim = a @ b.T
    n = sim.shape[0]
    abs_sim = sim.abs()
    perm = torch.arange(n, device=sim.device)
    used_c = torch.zeros(n, dtype=torch.bool, device=sim.device)
    for r in abs_sim.amax(dim=-1).argsort(descending=True).tolist():
        c = int(abs_sim[r].masked_fill(used_c, -1.0).argmax().item())
        perm[r] = c
        used_c[c] = True
    diag_val = abs_sim[torch.arange(n, device=sim.device), perm]
    for _ in range(iters):
        p_mat = abs_sim[:, perm]
        delta = p_mat + p_mat.T - diag_val.unsqueeze(1) - diag_val.unsqueeze(0)
        delta.fill_diagonal_(-1.0)
        if float(delta.max().item()) <= 1e-6:
            break
        flat_idx = int(delta.argmax().item())
        i, j = flat_idx // n, flat_idx % n
        pi, pj = int(perm[i].item()), int(perm[j].item())
        perm[i], perm[j] = pj, pi
        diag_val[i], diag_val[j] = abs_sim[i, pj], abs_sim[j, pi]
    signs = torch.where(sim[torch.arange(n, device=sim.device), perm] >= 0, 1.0, -1.0)
    return perm, signs


def probe_neon22_bfp15(fp8_model: Any, heldout_ids: Any, dev: Any) -> dict[str, Any]:
    """NEON-22 BFP15-64B vs FP32 vs BF16 vs EXP-061b INT8 at 512 & 32k horizons + OPUS-12 decay clamp."""
    import torch

    gdn_mod = next(m for m in fp8_model.modules if hasattr(m, "attn") and hasattr(m.attn, "qkv_proj"))
    la = gdn_mod.attn
    cap: dict[str, Any] = {}
    origs = []
    for pn in ("qkv_proj", "a_proj", "b_proj"):
        sub = getattr(la, pn, None)
        if sub is None:
            continue
        fn = sub.forward
        origs.append((sub, fn))

        def _mk(n: str, f: Any):
            def _hk(x: Any, *args: Any, **kwargs: Any):
                y = f(x, *args, **kwargs)
                if n not in cap:
                    cap[n] = y.detach().float()
                return y
            return _hk

        sub.forward = _mk(pn, fn)
    with torch.no_grad():
        fp8_model.forward(heldout_ids[0:1, :512])
    for sub, fn in origs:
        sub.forward = fn

    nk, nv = int(la.num_k_heads), int(la.num_v_heads)
    dk, dv = int(la.k_head_dim), int(la.v_head_dim)
    qkv = cap["qkv_proj"][0]
    q = torch.nn.functional.normalize(qkv[:, : nk * dk].view(512, nk, dk), dim=-1)
    q = q.repeat_interleave(nv // nk, dim=1).to(dev)
    k = torch.nn.functional.normalize(qkv[:, nk * dk : 2 * nk * dk].view(512, nk, dk), dim=-1)
    k = k.repeat_interleave(nv // nk, dim=1).to(dev)
    v = qkv[:, 2 * nk * dk : 2 * nk * dk + nv * dv].view(512, nv, dv).to(dev)
    a, b = cap["a_proj"][0].to(dev), cap["b_proj"][0].to(dev)
    a_log, dt_b = getattr(la, "a_log", None), getattr(la, "dt_bias", None)
    if a_log is not None and dt_b is not None:
        g_decay = torch.exp(-torch.exp(a_log.float().to(dev)) * torch.nn.functional.softplus(a + dt_b.float().to(dev)))
    else:
        g_decay = torch.exp(-torch.nn.functional.softplus(a).clamp(max=6.0) * 0.1)
    beta = torch.sigmoid(b)

    def _run(mode: str, steps: int, decay_mul: float = 1.0) -> tuple[float, float]:
        s_fp = torch.zeros((nv, dk, dv), dtype=torch.float32, device=dev)
        s_q = torch.zeros_like(s_fp)
        for t in range(steps):
            idx = t % 512
            kt, vt = k[idx], v[idx]
            gt = (g_decay[idx] ** decay_mul).view(nv, 1, 1)
            gt_fp = g_decay[idx].view(nv, 1, 1)
            bt = beta[idx].view(nv, 1)
            pfp = torch.bmm(s_fp.transpose(1, 2), kt.unsqueeze(-1)).squeeze(-1)
            s_fp = gt_fp * s_fp + torch.einsum("hd,he->hde", kt, bt * (vt - pfp))
            pq = torch.bmm(s_q.transpose(1, 2), kt.unsqueeze(-1)).squeeze(-1)
            s_q = gt * s_q + torch.einsum("hd,he->hde", kt, bt * (vt - pq))
            if mode == "bf16":
                s_q = s_q.bfloat16().float()
            elif mode == "int8":
                sc = (s_q.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
                s_q = (s_q / sc).round().clamp(-127, 127) * sc
            elif mode == "bfp15":
                s_q = quantize_bfp15_block32(s_q)
        rel = float((s_q - s_fp).norm() / s_fp.norm().clamp(min=1e-8))
        ro_fp = torch.bmm(s_fp.transpose(1, 2), q[-1].unsqueeze(-1)).squeeze(-1)
        ro_q = torch.bmm(s_q.transpose(1, 2), q[-1].unsqueeze(-1)).squeeze(-1)
        return rel, float((ro_q - ro_fp).norm() / ro_fp.norm().clamp(min=1e-8))

    out: dict[str, Any] = {}
    for mode in ("bf16", "int8", "bfp15"):
        r512, _ = _run(mode, 512)
        r32k, o32k = _run(mode, 32768)
        out[mode] = {
            "rel_err_512": round(r512, 7), "rel_err_32k": round(r32k, 7),
            "readout_rel_32k": round(o32k, 7), "drift_ratio_32k_over_512": round(r32k / max(r512, 1e-9), 2),
        }
    out["bfp15_vs_bf16_32k_improvement_x"] = round(
        out["bf16"]["rel_err_32k"] / max(out["bfp15"]["rel_err_32k"], 1e-9), 1
    )
    out["bfp15_state_mib_per_seq"] = 30.0
    out["opus12_decay_clamp_int8_32k"] = {str(dm): round(_run("int8", 32768, dm)[0], 6) for dm in (1.0, 1.02, 1.05)}
    return out


def probe_neon06_bode_gdn(fp8_model: Any, cal_ids: Any, dev: Any) -> dict[str, Any]:
    """NEON-06: Bode-plot temporal Sigma-Delta Hessian vs static H on L0 GDN qkv_proj."""
    import torch
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    gdn_mod = next(m for m in fp8_model.modules if hasattr(m, "attn") and hasattr(m.attn, "qkv_proj"))
    la = gdn_mod.attn
    xs: list[Any] = []
    orig_fn = la.qkv_proj.forward

    def _hk(x: Any, *args: Any, **kwargs: Any):
        xs.append(x[0].detach().float())
        return orig_fn(x, *args, **kwargs)

    la.qkv_proj.forward = _hk
    with torch.no_grad():
        for r in range(min(8, cal_ids.shape[0])):
            fp8_model.forward(cal_ids[r : r + 1, :512])
    la.qkv_proj.forward = orig_fn

    X = torch.stack(xs, dim=0)
    B, T, D = X.shape
    conv_w = la.conv1d.weight.data.detach().float().squeeze(1).to(dev) if hasattr(la, "conv1d") else None
    a_log = getattr(la, "a_log", None)
    mean_alpha = float(torch.exp(-torch.exp(a_log.float().to(dev)) * 0.693).max().item()) if a_log is not None else 0.94
    c_mean = conv_w[: min(256, conv_w.shape[0])].mean(dim=0) if conv_w is not None else torch.full((4,), 0.25, device=dev)

    w_lag = 24
    g = torch.zeros(2 * w_lag, device=dev)
    for t in range(2 * w_lag):
        g[t] = (mean_alpha * g[t - 1] if t > 0 else 0.0) + (c_mean[t] if t < len(c_mean) else 0.0)
    psi = {tau: float((g[:w_lag] * g[tau : tau + w_lag]).sum().item()) for tau in range(w_lag)}

    Xf = X.reshape(-1, D).to(dev)
    H_sum = (Xf.T @ Xf)
    H_static = H_sum / float(Xf.shape[0])
    H_bode = psi[0] * H_static
    for tau in range(1, w_lag):
        if abs(psi[tau]) < 1e-6:
            continue
        x0, x1 = X[:, tau:, :].reshape(-1, D).to(dev), X[:, :-tau, :].reshape(-1, D).to(dev)
        cross = (x0.T @ x1) / float(x0.shape[0])
        H_bode = H_bode + psi[tau] * (cross + cross.T)
    evals, evecs = torch.linalg.eigh(0.5 * (H_bode + H_bode.T))
    H_bode_psd = (evecs * evals.clamp(min=1e-5).unsqueeze(0)) @ evecs.T
    H_bode_psd = H_bode_psd * (torch.trace(H_static) / torch.trace(H_bode_psd).clamp(min=1e-8)) * float(Xf.shape[0])

    w_qkv = la.qkv_proj.inner.get_weight_tensor().detach().float().to(dev)[:, :512].contiguous()
    qa_s = {
        "K": 2, "seed": 0, "sigma_reg": 0.025, "mcg": True, "fast_g_scale": True,
        "no_refit": True, "post_ldlq_sv": True, "apply_out_scales": True,
        "devices": [dev], "device_ratios": None,
    }
    hd_s = {"H": H_sum.float(), "count": float(Xf.shape[0]), "finalized": False, "device": dev}
    hd_b = {"H": H_bode_psd.float(), "count": float(Xf.shape[0]), "finalized": False, "device": dev}
    wq_stat, _, _ = quantize_exl3(w_qkv, hd_s, dict(qa_s), True)
    wq_bode, _, _ = quantize_exl3(w_qkv, hd_b, dict(qa_s), True)

    def _iir_mse(w_q: Any) -> float:
        err_seq = X.to(dev) @ (w_q.float() - w_qkv)
        acc = torch.zeros((B, 512), device=dev)
        tot = 0.0
        for t in range(T):
            acc = mean_alpha * acc + err_seq[:, t, :]
            tot += float(acc.square().mean().item())
        return tot / float(T)

    mse_stat, mse_bode = _iir_mse(wq_stat), _iir_mse(wq_bode)
    return {
        "mean_alpha_probe": round(mean_alpha, 4),
        "iir_state_mse_static_2b": round(mse_stat, 6),
        "iir_state_mse_bode_2b": round(mse_bode, 6),
        "state_mse_reduction_pct": round((mse_stat - mse_bode) / max(mse_stat, 1e-12) * 100.0, 2),
    }
