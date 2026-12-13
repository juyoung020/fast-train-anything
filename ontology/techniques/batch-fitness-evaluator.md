# Batch fitness evaluator (bfe) decoupled from the algorithm: decision vector batches sent to a process pool at once (`batch-fitness-evaluator`)

- Category: `cpu-parallel`
- Bottleneck: `python-overhead`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Batch fitness evaluator (bfe) decoupled from the algorithm — sends batches of decision vectors to a process pool at once

## Cases

### [esa/pygmo2](../../analyses/esa__pygmo2.md)

- Evidence: [pygmo/_py_bfes.py · mp_bfe.__call__](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_py_bfes.py)
- Use in training: Reference for designing an interface that hands per-generation candidates (CMA-ES etc.) to a GPU batch evaluator (vectorized env rollouts) — swapping only the bfe changes the parallel scheme.
- Pitfalls: One task per dv, so with cheap fitness pickle/IPC dominates → chunksize must be set.
- Pitfalls: The problem object is sent with every dv (pre-serialized bytes, but IPC scales with size).

```
pprob = pickle.dumps(prob)          # problem serialized only once
async_args = [(pprob, pickle.dumps(dv)) for dv in dvs]
ret = mp_bfe._pool.map_async(_mp_ipy_bfe_func, async_args, chunksize=self._chunksize)
fvs = np.array([pickle.loads(fv) for fv in ret.get()])
```

