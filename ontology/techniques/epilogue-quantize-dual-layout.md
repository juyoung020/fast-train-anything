# Write the FP8 operands (row-major + transposed) needed by the next GEMM directly in the epilogue while tiles are in registers, removing separate quantize/transpose passes (`epilogue-quantize-dual-layout`)

- Category: `kernel-fusion`
- Bottleneck: `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Write the FP8 operands the next GEMM needs (row-major + transposed) directly in the epilogue while tiles are in registers, removing separate quantize/transpose passes

## Cases

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [track_1_short/perf/kernels/mlp.py · linear_relu_square_kernel (EMIT_F8, EMIT_T constexpr)](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/mlp.py)
- Effect: claim: a separate transpose pass measured +10.7 s per run even when bandwidth-optimal; source: track_1_short/perf/kernels/mlp.py; conditions: one 8xH100 speedrun
- Use in training: In low-precision training, attach quantization/transposition to the producer GEMM epilogue instead of standalone kernels.
- Pitfalls: unused epilogues must be dead-code-eliminated via constexpr flags to avoid raising register pressure.

