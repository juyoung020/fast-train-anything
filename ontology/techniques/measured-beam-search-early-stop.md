# Compile kernel optimization action candidates (upcast, local, TC, padto) in parallel in a process pool (10 s timeout, 3000 uop cap) (`measured-beam-search-early-stop`)

- Category: `autotuning`
- Bottleneck: `developer-time`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Compile kernel-optimization action candidates (upcast, local, TC, padto) in parallel in a process pool (10 s timeout, uop cap 3000), stop measuring if over 3x the current best, drop candidates with 1000x the minimum compute, and end if improvement is under 0.01us

## Cases

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- Evidence: [tinygrad/codegen/opt/search.py · beam_search / _time_program / _try_compile](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/search.py)
- Use in training: Apply parallel compilation + early stopping + identical-binary removal + caching directly to auto-tuning of hand-written sim and training kernels
- Pitfalls: Candidates producing the same binary (lib) are not measured twice, via seen_libs
- Pitfalls: Dynamic variables are measured at the midpoint of their range - not optimal if different from the real distribution
- Pitfalls: BEAM is very slow on the first run - reuse via a disk cache key (ast, device, width)

```
for i, proc in ((map if pool is None else pool.imap_unordered)(_try_compile, enumerate(candidates))):
  if least_compute_ops*1000 < this_compute_ops: continue
  tms = _time_program(prg, var_vals, args, early_stop=beam[0][1]*3,
                      clear_l2=hasattr(dev, 'invalidate_caches'), ...)
exiting = len(opts) == 0 or (opts[0][1] < min_progress) or ((beam[0][1]-opts[0][1]) < min_progress)
if CACHELEVEL >= 1: diskcache_put("beam_search", key, beam[0][0].applied_opts)
```

