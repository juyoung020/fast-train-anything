# Compute FLOP/s, DRAM bandwidth, arithmetic intensity, and vectorization ratio from hardware counter event groups and formulas (`hw-counter-derived-metrics`)

- Category: `diagnose`
- Bottleneck: `compute-bound`, `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Compute FLOP/s, DRAM bandwidth, arithmetic intensity and vectorization ratio from bundles of hardware counter events and formulas

## Cases

### [RRZE-HPC/likwid](../../analyses/RRZE-HPC__likwid.md)

- Evidence: [groups/skylakeX/MEM_DP.txt · METRICS](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/groups/skylakeX/MEM_DP.txt), [groups/zen4/MEM.txt · METRICS](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/groups/zen4/MEM.txt)
- Use in training: Check whether a CPU env sim is memory-bound (arithmetic intensity < machine balance) and move to SoA/SIMD if the vectorization ratio is low
- Pitfalls: FP_ARITH counters count FMA as 2 FLOP but cannot distinguish masked AVX-512 lanes
- Pitfalls: Memory controller (MBOX) counters are per socket - cannot be attributed per thread

```
DP [MFLOP/s]  1.0E-06*(PMC0*2.0+PMC1+PMC2*4.0+PMC3*8.0)/time
Memory bandwidth [MBytes/s] 1.0E-06*(MBOX0C0+...+MBOX5C1)*64.0/time
Operational intensity [FLOP/Byte] (PMC0*2.0+PMC1+PMC2*4.0+PMC3*8.0)/((MBOX...)*64.0)
Vectorization ratio [%] 100*(PMC0+PMC2)/(PMC0+PMC1+PMC2)
```

