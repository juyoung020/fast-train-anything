# Register repeated range names once and reuse handles (no per-call string copy); separate libraries by domain (`registered-string-handles`)

- Category: `diagnose`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Register a recurring range name once and reuse it via a handle (no string copy per call), separate libraries with domains

## Cases

### [NVIDIA/NVTX](../../analyses/NVIDIA__NVTX.md)

- Evidence: [c/include/nvtx3/nvtx3.hpp · nvtx3::registered_string::get, nvtx3::domain::get, scoped_range_in](https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtx3.hpp)
- Use in training: For ranges called thousands of times per step, registered strings reduce instrumentation distortion
- Pitfalls: unique_range (overlapping non-nested ranges) adds overhead

```
// Using message copies the whole string every time - a burden in performance-sensitive code
// Register once with registered_string::get<tag>(), then use the cheap handle
nvtx3::scoped_range r{"some_function"};   // RAII range
```

