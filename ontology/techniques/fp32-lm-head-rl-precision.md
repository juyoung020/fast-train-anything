# Fix train/inference token probability mismatch in RL with an FP32 LM head (`fp32-lm-head-rl-precision`)

- Category: `precision`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 1

Also known as: Resolve the training-inference token-probability mismatch in RL with an FP32 LM output layer

## Cases

### [ref/minimax](../../analyses/ref__minimax.md)

- Evidence: [https://arxiv.org/abs/2506.13585 · precision mismatch](https://arxiv.org/abs/2506.13585)
- Effect: claim: Training-inference probability correlation about 0.9 -> 0.99, reward growth restored; source: https://arxiv.org/abs/2506.13585; conditions: ''
- Use in training: The first thing to check when RL reward does not rise.

