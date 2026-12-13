# optiland/optiland

## Overview
Optical design and optimization (NumPy/PyTorch backends, differentiable ray tracing). Not a training domain, but its **speed-engineering discipline** is the best in this batch. `docs/developers_guide/performance_internals.rst` manages, in a table, the principle of "one general reference code + region-limited fast paths, bit-identical", plus each path's region, how to turn it off, and where to check it.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| About 3x for tracing 1 million rays (split tracing) | performance_internals.rst | Windows only; on Linux it is 1.4~1.6x slower so it is disabled |
| 5~7% slower if unused code is in the loop | Same document | Cooke triplet, 30k and 200k rays |

## Techniques
1. **Region-limited fast path** (`_trace_plan.py::trace_with_plan`): `type(x) is T` exact check, False if outside the region → general path.
2. **Bit-identical tests** (`tests/utils.py::assert_bits_equal`): down to NaN positions and sign bits. Same operation order, `x**2` is `x*x` for arrays and `pow` for scalars.
3. **Plan table + single numba kernel** (`_trace_kernel.py::_trace_blocks`): an int/float table is generated for each trace, not cached.
4. **256-ray blocks resident in cache**: while a block passes through all surfaces, it stays in L1/L2.
5. **Two specialized kernels** (`trace_basic_plan`/`trace_plan`, flags per_ray and newton).
6. **nogil dynamic chunk scheduling** (`_run_parts`): shared counter, about 4 chunks per thread.
7. **Bulk copy of CUDA host values** (`_host_values.py`): the `bool()`/`isinf` check values go in a single D2H.
8. **Evaluation epoch memo** (`_epoch.py`): not used at 128 rays or fewer since epoch management costs more (measured).
9. **Contiguous interval deduplication** (`fields/field_types/_runs.py`): interval decisions by bits (distinguishing -0.0).
10. **Allocator threshold split** (`_chunked_trace.py`): avoids Windows VirtualAlloc page faults.
11. **Super-bundle evaluator** (`optimization/batched_evaluator.py`).
12. **A/B crossed relative gate** (`benchmarks/perf_regression.py`).

Use in training: applicable as is to generated simulator kernels: (a) keep the original path as a reference and make the fast path region-limited + bit comparison, (b) bring scalar reads for branching down to 1 D2H per step, (c) remove rare features from the default kernel with specialization flags, (d) judge performance by A/B crossing on the same machine + an A/A noise floor.

## Verification and measurement
- Bit comparison with the fast path on/off, testing the host-value scoped path on CPU without a GPU.
- Performance gate: alternate two refs, fresh interpreter, warm-up, `gc.collect()+gc.freeze()`, minimum, fail-ratio + min-delta (under the default 40 ms, min-delta decides), re-check only the slow ones 10 times. A record that the same code gave a 1.22/0.80 ratio on a GitHub runner.

## Anti-patterns
- Even code that never runs changes the machine code when it sits in the loop nest, costing 5~7%.
- Split tracing has opposite effects per OS: do not generalize without measurement.

## Sources
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/docs/developers_guide/performance_internals.rst
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/benchmarks/perf_regression.py
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/backend/numpy_backend/_trace_kernel.py
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/_trace_plan.py
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/_host_values.py
- https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/optimization/batched_evaluator.py
