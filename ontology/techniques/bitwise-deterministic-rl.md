# Bitwise-reproducible RL runs via deterministic inference (SGLang) + Megatron deterministic mode + fixed NCCL Ring and cuBLAS workspace (`bitwise-deterministic-rl`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Bit-reproducible RL experiments with deterministic inference (SGLang) + Megatron deterministic mode + pinned NCCL Ring and cuBLAS workspace

## Cases

### [THUDM/slime](../../analyses/THUDM__slime.md)

- Evidence: [docs/en/advanced/reproducibility.md · deterministic training](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/reproducibility.md)
- Use in training: Compare training curves before and after optimization bit by bit to judge whether the result changed
- Pitfalls: FlashAttention 3 must be removed

```
--sglang-enable-deterministic-inference
--sglang-attention-backend flashinfer
--deterministic-mode
"NCCL_ALGO": "Ring", "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"
```

