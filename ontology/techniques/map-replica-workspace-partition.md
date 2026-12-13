# Function.map(n, openmp/thread): partition arg/res/iw/w by i*sz per replica i, check out memory objects ahead for lock-free parallelism (`map-replica-workspace-partition`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `lock-contention`
- Repositories: 1

Also known as: Function.map(n, openmp|thread) — partition arg/res/iw/w by i*sz per replica i, pre-checkout memory objects for lock-free parallelism

## Cases

### [casadi/casadi](../../analyses/casadi__casadi.md)

- Evidence: [casadi/core/map.cpp · OmpMap::eval (#pragma omp parallel for reduction(||:flag), scoped_checkout ind[i]), OmpMap::init (alloc_w(f_.sz_w()*n_)), ThreadMap::eval / ThreadsWork](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/map.cpp)
- Use in training: When evaluating dynamics of N envs bundled in one function, prepartition per-replica workspaces to eliminate shared state and locks across threads.
- Pitfalls: Builds without WITH_OPENMP / CASADI_WITH_THREAD warn and fall back to serial
- Pitfalls: Work arrays grow n-fold

```
std::vector< scoped_checkout<Function> > ind; ind.reserve(n_);
for (casadi_int i=0; i<n_; ++i) ind.emplace_back(f_);
#pragma omp parallel for reduction(||:flag)
... f_(arg1, res1, iw + i*sz_iw, w + i*sz_w, ind[i])
```

