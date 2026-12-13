# Memoize parsing of static package data (`memoize-static-data-load`)

- Category: `data-pipeline`
- Bottleneck: `serialization`
- Repositories: 1

## Cases

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- Evidence: [src/pysampling/algorithms/sobol.py · parse_file](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/sobol.py)
- Use in training: Parse airfoil tables, terrain and config files read at every environment creation once per process and cache them.

```
@cache
def parse_file(path_to_file):
    # The direction-number tables are static package data, so parsing the same
    # file is memoized -- otherwise every SobolSampling() re-reads ~1000 rows.
```

