# Train three-branch sparse attention from scratch: compressed (l=32,d=16), selected (block 64, 16 blocks), sliding window (512) (`native-sparse-attention-three-branch`)

- Category: `attention-kernels`
- Bottleneck: `algorithmic-complexity`, `memory-bandwidth`
- Repositories: 1

Also known as: Train three-branch sparse attention from scratch - compression (l=32, d=16), selection (block 64, 16 blocks), sliding window (512) - with a Triton kernel that loads the selected blocks into SRAM per GQA group

## Cases

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2502.11089 · NSA 3.4 Kernel Design](https://arxiv.org/abs/2502.11089)
- Effect: claim: At 64k forward 9.0x, backward 6.0x (vs FlashAttention-2), decode expected 11.6x; source: https://arxiv.org/abs/2502.11089; conditions: Decode is an estimate based on memory-access volume
- Use in training: Cut long-context training cost with a learnable sparse structure.

