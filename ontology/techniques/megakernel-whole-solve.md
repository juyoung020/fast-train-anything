# One kernel for the whole solve instead of per-op kernels (`megakernel-whole-solve`)

- Category: `kernel-structure`
- Bottleneck: `memory-roundtrip`, `python-overhead`
- Repositories: 1

Also known as: At every trace build integer (step kind) and real (value) plan tables from live objects, and one numba kernel passes through all surfaces

## Cases

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [optiland/surfaces/_trace_plan.py · trace_with_plan / plan builder](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/_trace_plan.py), [optiland/backend/numpy_backend/_trace_kernel.py · _trace_blocks / trace_plan / trace_basic_plan](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/backend/numpy_backend/_trace_kernel.py)
- Use in training: A 'data-driven megakernel' that serializes the component list (surfaces, obstacles, sensors) into a small table on every call and passes it to a single kernel
- Pitfalls: The first trace takes several seconds to compile - with the numba disk cache later processes take under 1 second
- Pitfalls: The plan is not cached, so object changes are reflected in the next trace right away (build cost is small)

```
# two small tables with one row per surface, an integer table (the kind of
# each step) and a float table (the values of each step). No plan is kept between traces
```

