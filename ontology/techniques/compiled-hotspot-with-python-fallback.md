# Register Cython (C++) and pure Python versions of hot functions under the same name, auto-selected (`compiled-hotspot-with-python-fallback`)

- Category: `codegen`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Register the hot function's Cython (C++) version and pure-Python version under the same label and select automatically

## Cases

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- Evidence: [pymoo/functions/__init__.py · get_functions / FunctionLoader.load](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/__init__.py), [pymoo/functions/compiled/non_dominated_sorting.pyx · c_fast_non_dominated_sort](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/compiled/non_dominated_sorting.pyx)
- Use in training: Keep both a native version and a reference Python version of a training environment's hot functions (reward, collision), select by the same key, and check equivalence with the reference version.
- Pitfalls: If there is no compiled version it silently falls back to slow Python -> notify via a warning (warnings.warn) and make it suppressible

```
"fast_non_dominated_sort": {
    "python": fast_non_dominated_sort,
    "cython": "pymoo.functions.compiled.non_dominated_sorting",
},
if mode == "auto": mode = "cython" if self.is_compiled else "python"
```

