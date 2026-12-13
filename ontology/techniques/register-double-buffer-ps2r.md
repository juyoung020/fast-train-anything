# Double-buffer smem→register loads too (RA/RB[reg_load_idx]) to overlap with mma (`register-double-buffer-ps2r`)

- Category: `async-pipelining`
- Bottleneck: `latency-bound`, `register-pressure`
- Repositories: 1

Also known as: Double-buffer smem->register loads in 2 stages (RA/RB[reg_load_idx]) to overlap with mma

## Cases

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- Evidence: [src/mma/mma_async_pg2s_ps2r.cu · ps2r variant](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_pg2s_ps2r.cu), [src/mma/mma_async_stage3.cu · RA[reg_load_idx][i] / RB[reg_load_idx][j_s]](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu)
- Use in training: Overlap loading the next fragment with the current mma in the inner k loop of a kernel
- Pitfalls: Doubles registers - check the limit together with accumulators RC[4][8][2] for a 64x64 warp tile

