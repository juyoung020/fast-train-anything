# Check CPU frequency governor, ASLR, SMT state and warn about noise; help rerun with ASLR off (`noise-source-warnings`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Inspect CPU frequency governor, ASLR and SMT state to warn about noise, helper to rerun with ASLR off

## Cases

### [google/benchmark](../../analyses/google__benchmark.md)

- Evidence: [src/sysinfo.cc · CpuScaling (scaling_governor)](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/sysinfo.cc), [docs/reducing_variance.md · MaybeReenterWithoutASLR](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/docs/reducing_variance.md)
- Use in training: Before CPU env sim benches use the performance governor and core pinning, record state in result JSON
- Pitfalls: Turbo and SMT sibling threads sharing a core make results jitter (docs)

```
StrCat("/sys/devices/system/cpu/cpu", cpu, "/cpufreq/scaling_governor");
sudo cpupower frequency-set --governor performance
```

