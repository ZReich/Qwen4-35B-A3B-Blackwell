# Credits & Attribution

This repository builds on open-source inference engines, model checkpoints, and Blackwell optimization research. All external work and prior art referenced or adapted here is explicitly credited below.

| Project / Model / Idea | Author / Organization | Link | License | How Used or Referenced |
|---|---|---|---|---|
| **Qwen4-35B-A3B-FP8** | Qwen / Alibaba | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Apache-2.0 | Target checkpoint (`qwen4_moe` hybrid 30x GDN + 10x QSA + 256E MoE + PLE + HC). |
| **TensorFold** | `ashhart` | [ashhart/TensorFold](https://github.com/ashhart/TensorFold) | Open-source | Target native Zig + CUDA inference engine for `sm_120` and `sm_121`. |
| **local-ai-lab** | Zach Reichert (`ZReich`) | [ZReich/local-ai-lab](https://github.com/ZReich/local-ai-lab) | Apache-2.0 | Blackwell `sm_120`/`sm_121` Speed Climb methodology, `roofline.py`, `TF_KPROF`, and `A-B-B-A` gate tooling. |
| **MiaAI-Lab** | `MiaAI-Lab` | — | Open-source | DGX Spark (`sm_121`) and Blackwell serving recipes and quant tooling (`exl3-fast-quant`). |
| **SealKV & HybridQuant** | Lijie Yang, Tri Dao et al.; Minseok Shin | [arXiv:2612.02036](https://arxiv.org/abs/2612.02036), [arXiv:2611.38968](https://arxiv.org/abs/2611.38968) | CC BY 4.0 / Open | Hybrid KV/GDN precision reallocation and `ANCHOR2` KV compression context. |
