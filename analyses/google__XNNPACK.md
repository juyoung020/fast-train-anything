# google/XNNPACK

## Overview
A mobile and server CPU inference backend (TFLite, ExecuTorch, MediaPipe). Mass-generated microkernels + per-core hand-scheduled assembly + indirect-buffer convolution.

## Techniques
### A53 in-order scheduling (`microarch-tuned-kernel-variants`)
`src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in`:
```asm
LDR   d3, [x3], 8          // a0 (64-bit)
INS   v19.d[1], x4         // insert the upper half of b from an integer register
FMLA  v20.4s, v16.4s, v0.s[0]
LDR   x4, [x9], 8
```
A 128-bit load is split into a 64-bit LDR + INS and paired with FMLA for dual issue. For mr<4, row pointers are overlapped with CSEL, with no branches.

### HMP kernel selection (`isa-feature-tiered-kernels`): `src/configs/gemm-config.c`, per-core tables for big/little cores.
### Indirect-buffer convolution (`indirection-buffer-conv`): `src/indirection.c`, padding via a zero-buffer pointer.
### Weight prepacking (`offline-weight-repack`), template generation (`generated-simd-kernel`), PRFM prefetch.

## Use in training
Pack the rollout policy copy only once at synchronization; use indirect buffers instead of im2col for CPU image encoders; measure per core type on edge boards.

## Sources
- https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in
- https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/configs/gemm-config.c
- https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/indirection.c
