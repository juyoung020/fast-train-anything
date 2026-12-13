# ECM model: predict cycles per cache line as max(T_OL, Σ T_nOL); compute saturating core count from memory-bus utilization (`ecm-performance-model`)

- Category: `diagnose`
- Bottleneck: `cache-miss`, `compute-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: ECM model: predict cycles per cache line as max(T_OL, Σ T_nOL), compute the saturation core count from memory-bus utilization

## Cases

### [RRZE-HPC/kerncraft](../../analyses/RRZE-HPC__kerncraft.md)

- Evidence: [kerncraft/models/ecm.py · ECM.analyze, ECMCPU.analyze (T_comp, T_RegL1)](https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/models/ecm.py)
- Use in training: In CPU parallel env sims, precompute from how many cores memory bandwidth saturates to set the worker-count cap (prevents oversubscription)
- Pitfalls: Simplification that all caches scale with the core count (stated in a comment as 'WRONG but good enough')
- Pitfalls: Not supported if overlap flips back and forth between levels

```
ECM_OL, ECM_nOL = [T_comp], []          # overlapping part / non-overlapping data transfer
... for each cache level, add to OL or nOL by whether 'transfers overlap'
self.results['total cycles'] = self._CPU.conv_cy(max(sum(ECM_nOL), *ECM_OL))
if c * T_MEM > (T_ECM + utilization[c-1] * (c-1) * T_MEM / 2): ... scaling cores = c
```

