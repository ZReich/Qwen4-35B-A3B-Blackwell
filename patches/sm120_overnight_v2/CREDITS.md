# Credits & Attribution — `sm_120` Overnight Speed Climb v2

Every external project, researcher, and open-source contributor whose ideas, kernels, or methods inspired or are built upon in `patches/sm120_overnight_v2/` is credited below:

| Project / Contribution | Author / Handle | Direct URL | License | Exact Piece Used / Adapted |
|---|---|---|---|---|
| **TensorFold** | `ashhart` (`@ashxhart`) | https://github.com/ashhart/TensorFold | Apache-2.0 | Base `flashnext` + `DFlash2` + `qmmf` + `route_rows` + `exl3_experts` engine (`d92575efe896`). |
| **Strata (`alesha-pro/Strata`)** | Alexey Fateev (`@superalesha`) | https://github.com/alesha-pro/Strata | Apache-2.0 | Inspired our verified pure-Zig multi-drafter fusion (`SAM` + extended copy windows verified losslessly on `DFlash2`). |
| **Online Suffix Automaton (SAM)** | A. Blumer, J. Blumer, D. Haussler, A. Ehrenfeucht, M. T. Chen, J. Seiferas (1985) | https://doi.org/10.1016/0304-3975(85)90073-8 | Public Algorithm | `O(1)` amortized online suffix automaton (`sam_drafter.zig`) with `last_pos`/`prev_pos` recency tracking. |
| **Flash Linear Attention / Chunk-WY GDN** | Songlin Yang et al. (`fla-org/flash-linear-attention`) | https://github.com/fla-org/flash-linear-attention | MIT | Inspired our `C=64` Chunk-WY block-recursive Neumann inversion Tensor-Core GDN prefill kernel (`flashnext_gdn_wy64.cuh`). |
| **exl3-fast-quant & `exl3_mxfp8.cu`** | `MiaAI-Lab` (`@MiaAI_lab`, `Mia-AiLab`) | https://github.com/MiaAI-Lab/exl3-fast-quant | MIT / Apache-2.0 | Blackwell `exl3_mxfp8.cu` kernel used in prefill-only `TF_FLASHNEXT_EXL3_PREFILL_MXFP8=1` (`sub >= 128`). |
| **ExLlamaV3** | `turboderp` (`turboderp-org`) | https://github.com/turboderp-org/exllamav3 | MIT | `exl3_experts.cu` foundation for our `tf_exl3_down_combine` dead-store elimination. |
| **SealKV** | Lijie Yang, Tri Dao et al. | https://arxiv.org/abs/2612.02036 | CC BY 4.0 | `sealkv3` 3.25-bpw FWHT-16 KV format accelerated via 0-ULP half-warp coalesced `uint64_t` loads in `flashnext_attn.cu`. |
