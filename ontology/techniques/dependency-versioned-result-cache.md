# Monotonic versions per parameter group (Watched) and declarative dependencies (@mode) + value-hash disk cache skip re-analysis on unrelated changes (`dependency-versioned-result-cache`)

- Category: `data-pipeline`
- Bottleneck: `preprocessing-cost`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Per-parameter-group monotonic versions (Watched) and declarative dependencies (@mode) + value-hash disk cache to skip re-analysis on unrelated changes

## Cases

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- Evidence: [flightlab/cache.py · Watched](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/cache.py), [flightlab/cache.py · mode](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/cache.py), [flightlab/cache.py · _disk_key](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/cache.py)
- Use in training: In multidisciplinary design optimization and interactive exploration, skip expensive VLM/aero recomputation when non-aero parameters like mass or propulsion change.
- Pitfalls: Omitting a group actually read from @mode(*groups) returns a stale cache; in-place array modification requires calling touch() or force=True
- Pitfalls: Disk cache uses pickle serialization, so use only in trusted local environments

```
if _same(self._values.get(name), value):
    return  # no-op assignment does not invalidate anything
self._values[name] = value
object.__setattr__(self, "_version", _next_version())
```

