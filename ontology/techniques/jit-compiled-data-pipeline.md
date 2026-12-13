# Compile preprocessing ops with Numba njit (nogil=True, fastmath, parallel prange) and run per batch in GIL-free threads (`jit-compiled-data-pipeline`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `preprocessing-cost`, `python-overhead`
- Repositories: 1

Also known as: Compile preprocessing ops with Numba njit(nogil=True, fastmath, parallel prange) and run per batch on GIL-free threads

## Cases

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- Evidence: [ffcv/pipeline/compiler.py · Compiler.compile / get_iterator](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/pipeline/compiler.py), [ffcv/loader/epoch_iterator.py · EpochIterator.run](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/loader/epoch_iterator.py)
- Use in training: Compile CPU loops like observation preprocessing and reward computation with Numba nogil for thread parallelism instead of processes (zero serialization cost)
- Pitfalls: set_num_threads changes both numba and torch thread counts — oversubscription if it overlaps training-side CPU threads

```
return njit(signature, fastmath=True, nogil=True, error_model='numpy',
            parallel=parallel)(code)
...
if cls.num_threads > 1: return prange
```

