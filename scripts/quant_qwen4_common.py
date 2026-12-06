#!/usr/bin/env python3
"""Shared helpers for Qwen4-35B-A3B sensitivity profiling, EXL3 conversion,
VRAM budget accounting, and checkpoint verification."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

MCG_MARKER = 0xCBAC1FED


def patch_exllamav3_qwen4(model_dir: str) -> float:
    """In-memory exllamav3 patches for Qwen4-35B-A3B-FP8 (no site-packages mutation).
    1) Alias Qwen4MoeForConditionalGeneration -> Qwen4ExpConfig/Model (text-only).
    2) Apply missing scalar weight_scale (~0.005127) in NGramEmbedding.forward."""
    import torch
    from safetensors import safe_open
    from exllamav3.architecture import architectures as exl_arch
    from exllamav3.architecture.qwen3_5 import Qwen3_5VLMoeBaseConfig
    from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel
    from exllamav3.architecture.qwen4_exp_mtp import Qwen4ExpMTPModel
    from exllamav3.model.config import no_default
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    if getattr(patch_exllamav3_qwen4, "_done", False):
        return float(patch_exllamav3_qwen4._ple_scale)

    Qwen4ExpConfig.arch_string = "Qwen4MoeForConditionalGeneration"

    def _patched_init(self, directory: str, **kwargs):
        Qwen3_5VLMoeBaseConfig.__init__(
            self, directory, "text_config", Qwen4ExpModel, None, Qwen4ExpMTPModel, **kwargs
        )
        pfx = lambda key: f"text_config->{key}"
        self.hc_mult = self.read_cfg(int, pfx("hc_count"), 4)
        self.indexer_n_heads = self.read_cfg(int, pfx("indexer_n_heads"), no_default)
        self.indexer_kv_heads = self.read_cfg(int, pfx("indexer_kv_heads"), 1)
        self.indexer_head_dim = self.read_cfg(int, pfx("indexer_head_dim"), no_default)
        self.indexer_budget = self.read_cfg(int, pfx("indexer_budget"), no_default)
        self.indexer_compress_ratio = self.read_cfg(int, pfx("indexer_compress_ratio"), 4)
        self.output_gate_type = self.read_cfg(str, pfx("output_gate_type"), "silu")
        self.ple_layer_ids = self.read_cfg(list, pfx("ple_layer_ids"), [])
        self.ple_embed_dim = self.read_cfg(int, pfx("ple_embed_dim"), no_default)
        self.ple_conv_kernel_size = self.read_cfg(int, pfx("ple_conv_kernel_size"), 4)
        self.ngram_size = self.read_cfg(int, pfx("ngram_size"), no_default)
        self.heads_per_ngram = self.read_cfg(int, pfx("heads_per_ngram"), no_default)
        self.ple_eos_token_id = self.read_cfg(int, pfx("eos_token_id"), no_default)

    Qwen4ExpConfig.__init__ = _patched_init

    orig_get_arch = exl_arch.get_architectures

    def _patched_get_arch():
        d = orig_get_arch()
        d["Qwen4MoeForConditionalGeneration"] = d["Qwen4ExpForConditionalGeneration"]
        return d

    exl_arch.get_architectures = _patched_get_arch

    idx = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))
    ws_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
    ws_shard = idx["weight_map"][ws_key]
    with safe_open(str(Path(model_dir) / ws_shard), framework="pt", device="cpu") as f:
        ple_scale = float(f.get_tensor(ws_key).float().item())

    orig_ngram_fwd = NGramEmbedding.forward

    def _scaled_ngram_fwd(self, x, params, out_dtype=None):
        out = orig_ngram_fwd(self, x, params, out_dtype=torch.float32) * ple_scale
        target_dtype = out_dtype or self.out_dtype or torch.half
        return out if out.dtype == target_dtype else out.to(target_dtype)

    NGramEmbedding.forward = _scaled_ngram_fwd
    patch_exllamav3_qwen4._done = True
    patch_exllamav3_qwen4._ple_scale = ple_scale
    return ple_scale


def layer_moe_bytes(gate_bits: int, up_bits: int, down_bits: int,
                    n_experts: int = 256, hidden: int = 2048, inter: int = 512) -> int:
    """Exact safetensors byte size of 1 Qwen4 MoE layer in EXL3 mcg format."""
    assert gate_bits == up_bits and gate_bits in (2, 3, 4) and down_bits in (2, 3, 4)
    gu_trellis = (hidden // 16) * (inter // 16) * (gate_bits * 16) * 2  # int16
    d_trellis = (inter // 16) * (hidden // 16) * (down_bits * 16) * 2
    gu_scales = (hidden + inter) * 2 + 4  # suh (fp16) + svh (fp16) + mcg (int32)
    d_scales = (inter + hidden) * 2 + 4
    return n_experts * (2 * (gu_trellis + gu_scales) + (d_trellis + d_scales))


def compute_vram_budget(
    layer_bits: dict[str, dict[str, int]],
    dense_mode: str = "fp8",
    head_mode: str = "fp8",
    embed_on_gpu: bool = False,
    include_mtp: bool = False,
    ctx: int = 131072,
    kv_bpp: float = 3.0,
    idx_dtype: str = "bf16",
    gdn_state_mode: str = "exp061b_int8",
    scratch_gib: float = 2.0,
) -> dict[str, Any]:
    """Compute exact component-by-component GPU VRAM budget for Qwen4-35B-A3B EXL3."""
    moe_bytes = sum(
        layer_moe_bytes(v["gate"], v["up"], v["down"]) for v in layer_bits.values()
    )
    nominal_bpw = sum(
        (v["gate"] + v["up"] + v["down"]) / 3.0 for v in layer_bits.values()
    ) / len(layer_bits)

    # Exact parameter counts verified against all 33 FP8 shard headers
    qsa_params = 272_629_760
    gdn_params = 1_006_632_960
    shared_params = 125_829_120
    hc_params = 342_360_064
    ple_proj_params = 20_971_520
    small_params = 39_810_176
    head_params = 508_559_360

    if dense_mode == "bf16":
        dense_bytes = (qsa_params + gdn_params + shared_params + hc_params) * 2
    elif dense_mode == "fp8":
        dense_bytes = (qsa_params + gdn_params + shared_params + hc_params) * 1 + 492 * 4096
    elif dense_mode == "exp072a_nvfp4":
        dense_bytes = (
            (qsa_params + shared_params + hc_params)
            + int(gdn_params * 0.5625)
            + 492 * 4096
        )
    else:
        raise ValueError(f"Unknown dense_mode: {dense_mode}")

    if head_mode == "bf16":
        head_bytes = head_params * 2
    elif head_mode == "fp8":
        head_bytes = head_params + 248320 * 4
    elif head_mode == "exl3_4b":
        head_bytes = int(head_params * 0.5) + (248320 + 2048) * 2
    else:
        raise ValueError(f"Unknown head_mode: {head_mode}")

    embed_bytes = head_params * 2 if embed_on_gpu else 0
    # Protected smalls widened to f32 in TensorFold device_weights (~91.6 MiB) + ple_proj (40 MiB)
    protected_bytes = small_params * 4 + ple_proj_params * 2
    mtp_bytes = int(858_673_920 * 0.40) if include_mtp else 0

    # State: 10 QSA layers (2 KV heads, d=256), 10 QSA indexers (128/4), 30 GDN layers (32x128x128)
    kv_bytes = int(10 * ctx * 2 * 2 * 256 * (kv_bpp / 8.0))
    idx_bytes = int(10 * (ctx // 4) * 128 * (2 if idx_dtype == "bf16" else 1))
    if gdn_state_mode == "exp061b_int8":
        gdn_state_bytes = (1 * 32 * 128 * 128 * 4) + (29 * 32 * 128 * 128 * 1) + (30 * 18432 * 4)
    elif gdn_state_mode == "bf16":
        gdn_state_bytes = 30 * 32 * 128 * 128 * 2 + (30 * 18432 * 4)
    else:
        gdn_state_bytes = 30 * 32 * 128 * 128 * 4 + (30 * 18432 * 4)
    scratch_bytes = int(scratch_gib * (1024 ** 3))

    total_bytes = (
        moe_bytes + dense_bytes + head_bytes + embed_bytes + protected_bytes + mtp_bytes
        + kv_bytes + idx_bytes + gdn_state_bytes + scratch_bytes
    )
    gib = 1024 ** 3
    return {
        "nominal_moe_bpw": round(nominal_bpw, 4),
        "dense_mode": dense_mode,
        "head_mode": head_mode,
        "ctx": ctx,
        "kv_bpp": kv_bpp,
        "gdn_state_mode": gdn_state_mode,
        "components_gib": {
            "moe_routed": round(moe_bytes / gib, 4),
            "dense_412": round(dense_bytes / gib, 4),
            "lm_head": round(head_bytes / gib, 4),
            "embed_tokens_gpu": round(embed_bytes / gib, 4),
            "protected_and_ple_proj": round(protected_bytes / gib, 4),
            "mtp": round(mtp_bytes / gib, 4),
            "qsa_kv_cache": round(kv_bytes / gib, 4),
            "qsa_indexer_cache": round(idx_bytes / gib, 4),
            "gdn_state": round(gdn_state_bytes / gib, 4),
            "cuda_scratch": round(scratch_bytes / gib, 4),
            "vit_gpu": 0.0,
            "ple_table_gpu": 0.0,
        },
        "total_vram_gib": round(total_bytes / gib, 4),
        "headroom_24gib": round(24.0 - total_bytes / gib, 4),
        "fits_24gib": total_bytes <= 24 * gib,
    }


def verify_exl3_checkpoint(ckpt_dir: str | Path) -> dict[str, Any]:
    """Programmatic verification of converted Qwen4 EXL3 checkpoint (all 40L x 256E)."""
    import torch
    from safetensors import safe_open

    root = Path(ckpt_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    assert cfg.get("architectures") == ["Qwen4MoeForConditionalGeneration"], cfg.get("architectures")
    assert cfg.get("model_type") == "qwen4_moe", cfg.get("model_type")
    qc = cfg.get("quantization_config", {})
    assert qc.get("quant_method") == "exl3" and qc.get("codebook") == "mcg" and qc.get("shared_gu_in") is True
    assert not (root / "preprocessor_config.json").exists(), "preprocessor_config.json must be absent for text-only"
    assert (root / "tokenizer-compat" / "tokenizer.json").is_file()

    # Zero symlinks allowed anywhere in checkpoint
    symlinks = [str(p) for p in root.rglob("*") if p.is_symlink()]
    assert not symlinks, f"Symlinks found: {symlinks[:5]}"

    idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    assert not any(k.startswith("model.visual.") for k in wm), "model.visual.* must be omitted"
    ple_keys = [k for k in wm if ".ple.ple_embedding." in k]
    assert len(ple_keys) >= 130, f"Expected PLE keys, got {len(ple_keys)}"

    layer_summary = {}
    total_moe_bytes = 0
    for layer_idx in range(40):
        shard_path = root / f"model-experts-{layer_idx:02d}.safetensors"
        assert shard_path.is_file(), f"Missing {shard_path}"
        total_moe_bytes += shard_path.stat().st_size
        gu_suh_ref = None
        gu_k, d_k = set(), set()
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for e in range(256):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    base = f"model.language_model.layers.{layer_idx}.mlp.experts.{e}.{proj}"
                    for suf in ("trellis", "suh", "svh", "mcg"):
                        assert f"{base}.{suf}" in keys, f"Missing {base}.{suf}"
                    assert f"{base}.mul1" not in keys, f"Forbidden mul1 in {base}"
                    mcg_val = int(f.get_tensor(f"{base}.mcg").item()) & 0xFFFFFFFF
                    assert mcg_val == MCG_MARKER, f"Bad mcg marker {hex(mcg_val)}"
                    tr = f.get_tensor(f"{base}.trellis")
                    assert tr.dtype == torch.int16 and tr.dim() == 3 and tr.shape[-1] in (32, 48, 64)
                    bpw = tr.shape[-1] // 16
                    suh = f.get_tensor(f"{base}.suh")
                    svh = f.get_tensor(f"{base}.svh")
                    assert torch.isfinite(suh).all() and torch.isfinite(svh).all()
                    if proj in ("gate_proj", "up_proj"):
                        gu_k.add(bpw)
                        if gu_suh_ref is None:
                            gu_suh_ref = suh
                        else:
                            assert torch.equal(suh, gu_suh_ref), f"L{layer_idx} e{e} {proj} suh mismatch!"
                    else:
                        d_k.add(bpw)
        assert len(gu_k) == 1 and len(d_k) == 1, f"L{layer_idx} mixed within layer: gu={gu_k} d={d_k}"
        gb, db = next(iter(gu_k)), next(iter(d_k))
        assert db >= gb, f"L{layer_idx} violates down>=gate: {db} < {gb}"
        layer_summary[layer_idx] = {"gate": gb, "up": gb, "down": db, "bytes": shard_path.stat().st_size}

    return {
        "verified": True,
        "layers_verified": 40,
        "experts_per_layer": 256,
        "shared_gu_in": True,
        "codebook": "mcg",
        "total_tensors": len(wm),
        "total_moe_gib": round(total_moe_bytes / (1024 ** 3), 4),
        "total_disk_gib": round(sum((root / s).stat().st_size for s in set(wm.values())) / (1024 ** 3), 4),
        "layer_summary": layer_summary,
    }


def default_plan_v1() -> dict[str, dict[str, int]]:
    """Sensitivity-calibrated ~2.63 bpw MoE (10.02 GiB MoE, 14.88 GiB P1 / 16.86 GiB P2)."""
    qsa = {3, 7, 11, 15, 19, 23, 27, 31, 35}
    high_gdn = {1, 8, 10, 14, 28, 30}  # empirically highest proxy / E2E held_kl sensitivity
    plan: dict[str, dict[str, int]] = {}
    for L in range(40):
        if L in (0, 39):
            plan[str(L)] = {"gate": 3, "up": 3, "down": 4}
        elif L in qsa or L in high_gdn:
            plan[str(L)] = {"gate": 3, "up": 3, "down": 3}
        else:
            plan[str(L)] = {"gate": 2, "up": 2, "down": 3}
    return plan


def default_plan_v2() -> dict[str, dict[str, int]]:
    """Sensitivity-calibrated ~2.28 bpw MoE (8.71 GiB MoE, 13.57 GiB P1 / 13.23 GiB P4)."""
    qsa = {3, 7, 11, 15, 19, 23, 27, 31, 35}
    low_gdn = {12, 13, 17, 18, 22, 26, 34, 36, 37, 38}  # lowest proxy g2u2d2 sensitivity
    plan: dict[str, dict[str, int]] = {}
    for L in range(40):
        if L in (0, 39):
            plan[str(L)] = {"gate": 3, "up": 3, "down": 3}
        elif L in qsa or L not in low_gdn:
            plan[str(L)] = {"gate": 2, "up": 2, "down": 3}
        else:
            plan[str(L)] = {"gate": 2, "up": 2, "down": 2}
    return plan


def build_config_payload(name: str, layer_bits: dict[str, dict[str, int]],
                         src_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    b_p1 = compute_vram_budget(layer_bits, dense_mode="fp8", head_mode="fp8", ctx=131072, kv_bpp=3.0)
    b_p2 = compute_vram_budget(layer_bits, dense_mode="bf16", head_mode="bf16", ctx=131072, kv_bpp=2.25)
    b_p4 = compute_vram_budget(layer_bits, dense_mode="exp072a_nvfp4", head_mode="exl3_4b", ctx=262144, kv_bpp=2.25)
    payload: dict[str, Any] = {
        "name": name,
        "architecture": "Qwen4MoeForConditionalGeneration",
        "model_type": "qwen4_moe",
        "quant_method": "exl3",
        "codebook": "mcg",
        "codebook_marker": hex(MCG_MARKER),
        "shared_gu_in": True,
        "out_scales": "always",
        "whole_bits_allowed": [2, 3, 4],
        "nominal_moe_bpw": b_p1["nominal_moe_bpw"],
        "dense_disk_format": "bf16",
        "head_disk_format": "bf16",
        "ple_disk_format": "f8_e4m3_with_bf16_scale_host_mmap",
        "vision_omitted": True,
        "control_tensor_policy": {
            "references": ["Shin 2026 arXiv:2611.38968 (C11)", "llama.cpp PR #33685"],
            "bf16_protected_patterns": [
                "hc_* / *hyper_connection*",
                "*in_proj_a*",
                "*in_proj_b*",
                "*conv1d*",
                "*self_attn.indexer.*",
                "*mlp.gate*",
                "*shared_expert_gate*",
            ],
            "gdn_state_precision": "fp32",
            "gdn_state_gib_note": "~0.0625 GiB (64 MiB); kept F32 to avoid 32k horizon drift",
        },
        "layer_bits": layer_bits,
        "vram_budgets_gib": {
            "p1_exp054_fp8_128k_sealkv3b": b_p1,
            "p2_bf16_dense_head_128k_anchor2": b_p2,
            "p4_exp072a_nvfp4_262k_anchor2": b_p4,
        },
    }
    if src_cfg is not None:
        tc = dict(src_cfg.get("text_config", {}))
        payload["text_config_summary"] = {
            "hidden_size": tc.get("hidden_size"),
            "num_hidden_layers": tc.get("num_hidden_layers"),
            "num_experts": tc.get("num_experts"),
            "num_experts_per_tok": tc.get("num_experts_per_tok"),
            "moe_intermediate_size": tc.get("moe_intermediate_size"),
            "full_attention_interval": tc.get("full_attention_interval"),
        }
    return payload


def copy_non_expert_assets(src_dir: Path, out_dir: Path, layer_bits: dict[str, dict[str, int]],
                           name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tc_src, tc_dst = src_dir / "tokenizer-compat", out_dir / "tokenizer-compat"
    if tc_dst.exists():
        shutil.rmtree(tc_dst)
    shutil.copytree(tc_src, tc_dst, symlinks=False)
    for fn in (
        "chat_template.jinja", "generation_config.json", "LICENSE",
        "tiktoken.model", "tokenization_qwen4.py", "tokenizer_config.json",
        "encoding_qwen4.py", "qwen4_detector.py",
    ):
        sp = src_dir / fn
        if sp.is_file():
            shutil.copy2(sp, out_dir / fn)
    for fn in ("chat_template.jinja", "tokenizer.json", "vocab.json", "merges.txt"):
        sp = tc_src / fn
        if sp.is_file() and not (out_dir / fn).exists():
            shutil.copy2(sp, out_dir / fn)
    for jp in list(src_dir.glob("*.jinja")) + list(tc_src.glob("*.jinja")):
        if jp.is_file() and not (out_dir / jp.name).exists():
            shutil.copy2(jp, out_dir / jp.name)
    src_cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    new_cfg = dict(src_cfg)
    new_cfg["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    new_cfg["model_type"] = "qwen4_moe"
    new_cfg["language_model_only"] = True
    new_cfg.pop("vision_config", None)
    b_p1 = compute_vram_budget(layer_bits, dense_mode="fp8", head_mode="fp8")
    new_cfg["quantization_config"] = {
        "quant_method": "exl3", "codebook": "mcg", "shared_gu_in": True,
        "out_scales": "always", "bits": b_p1["nominal_moe_bpw"],
        "expert_bpw": b_p1["nominal_moe_bpw"], "head_bits": 16,
        "dense_format": "bf16", "ple_format": "f8_e4m3", "layer_bits": layer_bits,
    }
    (out_dir / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8", newline="\n")
    plan_payload = build_config_payload(name, layer_bits, src_cfg)
    (out_dir / "plan.json").write_text(json.dumps(plan_payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def export_non_expert_shards(src_dir: Path, out_dir: Path, include_mtp: bool) -> dict[str, str]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_to_keys: dict[str, list[str]] = {}
    for k, sf in idx["weight_map"].items():
        if k.startswith("model.visual.") or ".mlp.experts." in k or (k.startswith("mtp.") and not include_mtp):
            continue
        shard_to_keys.setdefault(sf, []).append(k)
    dense_t, ple_t, mtp_t = {}, {}, {}
    for sf, keys in sorted(shard_to_keys.items()):
        with safe_open(str(src_dir / sf), framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                if ".ple.ple_embedding." in k:
                    ple_t[k] = t
                elif k.startswith("mtp."):
                    mtp_t[k] = t
                else:
                    dense_t[k] = t
    out_wm: dict[str, str] = {}
    def _save_split(tmap: dict[str, Any], prefix: str, limit: int) -> None:
        s_idx, cur_b, cur_d = 1, 0, {}
        for k in sorted(tmap):
            t = tmap[k]
            nb = t.numel() * t.element_size()
            if cur_d and cur_b + nb > limit:
                sn = f"{prefix}-{s_idx:05d}.safetensors"
                save_file(cur_d, str(out_dir / sn))
                for ck in cur_d:
                    out_wm[ck] = sn
                s_idx, cur_b, cur_d = s_idx + 1, 0, {}
            cur_d[k] = t
            cur_b += nb
        if cur_d:
            sn = f"{prefix}-{s_idx:05d}.safetensors"
            save_file(cur_d, str(out_dir / sn))
            for ck in cur_d:
                out_wm[ck] = sn
    _save_split(dense_t, "model-dense", 3_800_000_000)
    _save_split(ple_t, "model-ple", 4_000_000_000)
    if mtp_t:
        save_file(mtp_t, str(out_dir / "mtp.safetensors"))
        for mk in mtp_t:
            out_wm[mk] = "mtp.safetensors"
    return out_wm
