# Assembly for in-order Cortex-A53: split 128-bit loads into 64-bit LDR + INS to dual-issue with FMLA (`microarch-tuned-kernel-variants`)

- Category: `autotuning`
- Bottleneck: `developer-time`, `instruction-throughput`, `latency-bound`
- Repositories: 3

Also known as: Assembly for in-order Cortex-A53; split 128-bit loads into 64-bit LDR + INS to dual-issue with FMLA, pattern of '1 load + 1 INS + 2-3 FMLA' per block / Per-kernel performance parameters per core model (A55r1 2.986, A53 1.43, A73 2.56, A510 3.88, V1 13.43 MAC/cycle) and A55-specific assembly variants / Tuning is one bit (Generic / A55ish); out-of-order cores are insensitive to fine scheduling, so only one representative in-order core is tuned separately

## Cases

### [ARM-software/ComputeLibrary](../../analyses/ARM-software__ComputeLibrary.md)

- Evidence: [src/core/NEON/kernels/arm_gemm/kernels/a64_hybrid_fp32_mla_6x16.hpp · get_performance_parameters](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/kernels/a64_hybrid_fp32_mla_6x16.hpp), [src/core/NEON/kernels/arm_gemm/kernels/a64_hybrid_fp32_mla_6x16/a55.cpp · A55-specific variant](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/kernels/a64_hybrid_fp32_mla_6x16/a55.cpp)
- Use in training: Feed a per-device measured throughput table into the kernel selector

```
case CPUModel::A55r1: return { 2.986 };
case CPUModel::A53:   return { 1.43 };
case CPUModel::V1:    return { 13.43 };
```

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- Evidence: [src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in · Main loop - 4 floats of A (32 FMA + 8 LD64 A + 8 LDR B)](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in)
- Use in training: For policy inference on edge boards (Pi, phone little cores), measure and pick kernels per core type
- Pitfalls: On out-of-order cores this split only adds instructions → separate ld128 variant
- Pitfalls: When mr<4, CSEL overlaps row pointers to compute the same row redundantly (writing the same place too), no tail branch

```
# BLOCK 0
LDR         d3, [x3], 8                 // a0
INS         v19.d[1], x4                // b from second group
FMLA        v20.4s, v16.4s,  v0.s[0]
LDR         x4, [x9], 8                 // a1
FMLA        v22.4s, v16.4s,  v0.s[2]
FMLA        v24.4s, v16.4s,  v1.s[0]
```

### [google/ruy](../../analyses/google__ruy.md)

- Evidence: [ruy/tune.h · Tuning is for now only based on 1 bit: Generic / A55ish](https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/tune.h)
- Use in training: Minimize tuning variants; tune only in-order cores separately

```
// In practice, each of our asm code paths only needs one bit information to
// decide on tuning: whether the CPU is out-of-order or in-order.
```

