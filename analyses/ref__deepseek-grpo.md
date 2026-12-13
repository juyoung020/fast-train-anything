# GRPO (DeepSeekMath arXiv 2402.03300) · R1
Source: https://arxiv.org/abs/2402.03300, https://github.com/deepseek-ai/DeepSeek-R1
- Critic removed: G=64 answers per question, with reward (r−mean)/std used as the advantage of every token (process supervision is the sum of the normalized rewards of later steps).
- KL goes in the loss rather than the reward, with estimator π_ref/π − log(π_ref/π) − 1. β=0.04, lr 1e-6, max 1024 tokens, batch 1024, one update per exploration. 10% of past data is replayed when retraining the reward model.
- Effect: removes PPO's value-network memory and training.
- R1: RL without SFT (R1-Zero); distillation beats direct RL on small models.
- V3.2 stabilization (arXiv 2512.02556): importance-corrected unbiased KL, sequence masking of strongly diverging negative advantages, Keep Routing, Keep Sampling Mask, RL compute > 10% of pretraining.
