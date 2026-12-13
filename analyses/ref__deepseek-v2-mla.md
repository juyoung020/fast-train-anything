# DeepSeek-V2 (arXiv 2405.04434) — MLA
Source: https://arxiv.org/abs/2405.04434
236B (21B active). Versus a 67B dense model: training cost −42.5%, KV cache −93.3%, maximum generation throughput 5.76x. MLA = low-rank latent KV + decoupled RoPE, with the up-projection absorbed at inference (V3 inference/model.py absorb path).
ISCA25: per-token KV 70.272 KB vs Qwen-2.5 72B 327.680 KB (4.66x), LLaMA-3.1 405B 516.096 KB (7.28x).
