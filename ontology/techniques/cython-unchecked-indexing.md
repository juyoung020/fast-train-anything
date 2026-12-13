# Disable Cython bounds, negative-index, and zero-division checks + C++ vector (`cython-unchecked-indexing`)

- Category: `codegen`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Turn off Cython bounds checking, negative indexing and division-by-zero checks + C++ vector

## Cases

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- Evidence: [pymoo/functions/compiled/non_dominated_sorting.pyx · file-header directives](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/compiled/non_dominated_sorting.pyx)
- Use in training: When moving to a native extension, pair turning off checks with a comparison test against the reference implementation.
- Pitfalls: Turning off bounds checks makes out-of-range access a silent memory error - a comparison test against the Python version is needed

```
# distutils: language = c++
# cython: language_level=2, boundscheck=False, wraparound=False, cdivision=True
from libcpp.vector cimport vector
```

