# Split a large K block (64x576) into 9 TMA loads (64x64), starting GEMM as each piece arrives (`fine-grained-tma-gemm-pipelining`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `latency-bound`
- Repositories: 1

Also known as: Split a large K block (64x576) into 9 TMA loads (64x64) and start GEMM as soon as each piece arrives

## Cases

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- Evidence: [docs/20250422-new-kernel-deep-dive.md · Fine-grained TMA copy - GEMM pipelining](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- Use in training: Instead of waiting on one large tile load, use per-piece barriers to start the first GEMM early and reduce GPU idle

