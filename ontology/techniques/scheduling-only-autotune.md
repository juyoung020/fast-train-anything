# Auto-tune only quality-neutral scheduling knobs via deterministic replay (`scheduling-only-autotune`)

- Category: `measurement`
- Bottleneck: `developer-time`, `measurement-error`
- Repositories: 1

Also known as: Autotune only quality-neutral scheduling knobs via deterministic replay

## Cases

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- Evidence: [c/autotune.py · TUNABLE_KEYS](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/autotune.py)
- Use in training: A training throughput tuner should turn only result-invariant knobs like thread count and pipeline depth, judging result-changing settings (precision, batch, etc.) separately with an accuracy gate.

```
# Only scheduling / placement knobs belong here.  Quality-affecting knobs such
# as TOPK, TOPP, DRAFT, quantization and CACHE_ROUTE are intentionally excluded.
TUNABLE_KEYS = frozenset({"OMP_NUM_THREADS", "COLI_NUMA", "PIPE", "DIRECT", ...})
```

