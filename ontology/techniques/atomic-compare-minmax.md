# Min/max reductions via omp atomic compare when supported, else fall back to critical (`atomic-compare-minmax`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`
- Repositories: 1

Also known as: Min and max reductions use omp atomic compare (when supported), otherwise fall back to critical

## Cases

### [su2code/SU2](../../analyses/su2code__SU2.md)

- Evidence: [Common/include/parallelization/omp_structure.hpp · atomicMax / atomicMin / atomicAdd](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/parallelization/omp_structure.hpp)
- Use in training: Compute thread-local values first and update the shared variable with atomic compare only once to reduce critical-section contention
- Pitfalls: The nvcc host pass drops the atomic compare clause, so CUDA compilation units fall back to critical
- Pitfalls: AD types (non-arithmetic) can only use critical

```
template <class T, su2enable_if<std::is_arithmetic<T>::value> = 0>
inline void atomicMax(const T& local, T& shared) {
#pragma omp atomic compare
  shared = shared < local ? local : shared; }
```

