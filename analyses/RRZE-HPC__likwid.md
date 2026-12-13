# RRZE-HPC/likwid

## Overview
Linux HPC performance tools: perfctr (hardware counters), pin (thread pinning), bench (assembly microbenchmarks), topology, powermeter, marker API.

## Techniques
### Counter-derived metrics (`hw-counter-derived-metrics`)
`groups/skylakeX/MEM_DP.txt`: FP_ARITH 128/256/512B and scalar counters × 2/4/8/1 = DP FLOP/s, IMC CAS_COUNT×64 B = DRAM bandwidth, their ratio = arithmetic intensity (roofline x axis), vectorization ratio.
### Marker regions (`marker-region-counters`)
`LIKWID_MARKER_START("step")` ~ STOP.
### Thread pinning (`pthread-create-pinning`)
`pthread-overload.c`: the original is saved with `dlsym(RTLD_NEXT,"pthread_create")`, and new threads are pinned to cores in order. Runtime-managed threads are excluded by a `LIKWID_SKIP` hexadecimal mask.
### Hand-written assembly bandwidth kernel (`hand-asm-bandwidth-kernels`)
```asm
LOOP 32                       ; 32 doubles per iteration = 4 zmm
vmovaps zmm1, [STR1+GPR1*8]  ; ... unrolled into 4 independent registers
vfmadd213pd zmm1, zmm5, [STR2+GPR1*8]
vmovntpd [STR0+GPR1*8], zmm1 ; NT store: removes RFO
```
SVE 128/256/512 versions also exist.

## Use in training
CPU simulation environment: check arithmetic intensity with perfctr → if memory-bound, reduce data and use SoA; if compute-bound, check the vectorization ratio. Pin collection workers to cores with likwid-pin.

## Sources
- https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/groups/skylakeX/MEM_DP.txt
- https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/src/pthread-overload/pthread-overload.c
- https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/bench/x86-64/stream_mem_avx512.ptt
- https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/bench/x86-64/stream_avx512_fma.ptt
