# inducer/pyopencl analysis (relevance: partial)
OpenCL Python bindings + kernel generator. Commit `2a79474`. No speed claims.

## Techniques
1. **Binary cache** `pyopencl/cache.py::get_cache_key/get_dependencies`: source, options and device + `#include` header md5.
2. **Argument marshalling code generation** `pyopencl/invoker.py::generate_enqueue_and_set_args`: generates Python code per signature, `WriteOncePersistentDict` persistent cache.
3. **Bin memory pool** `src/mempool.hpp::bin_number`: bins by exponent + mantissa bits.
4. **Counter-based RNG** `clrandom.py::PhiloxGenerator`.
5. **Template kernels** elementwise/reduction/scan (segmented).
6. Device characteristic measurement `characterize/performance.py`.

## Use in training
Reproducible parallel resets with per-entity counter RNG, GAE with a segmented scan, variable buffers with a memory pool.

## Sources
- https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/cache.py
- https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/invoker.py
- https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/src/mempool.hpp
- https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/clrandom.py
