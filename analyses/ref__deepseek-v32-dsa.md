# DeepSeek-V3.2 (arXiv 2512.02556) — DSA
Source: https://arxiv.org/abs/2512.02556
- Lightning indexer: few heads, ReLU, FP8 possible. Top-k=2048 keys per query. Core attention O(L²)→O(Lk); the indexer is O(L²) but cheap.
- Implemented on MLA's MQA mode (the latent KV is shared by all heads).
- Dense warm-up: indexer only, KL (L1-normalized head-summed attention target), lr 1e-3, 1,000 steps × 16×128K = 2.1B tokens. Sparse training: lr 7.3e-6, 15,000 steps × 480×128K = 943.7B tokens.
- RL: post-training RL compute > 10% of pretraining, 1,827 agent environments, 85,000 tasks.
- Code: deepseek-ai/DeepSeek-V3.2-Exp, top-k kernel deepseek-ai/DeepSelect.
