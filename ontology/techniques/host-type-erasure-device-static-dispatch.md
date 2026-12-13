# Type-erase dispatcher-based classes via host virtual functions; call concrete types statically inside device kernels to remove GPU virtual calls (`host-type-erasure-device-static-dispatch`)

- Category: `kernel-structure`
- Bottleneck: `branch-divergence`, `instruction-throughput`
- Repositories: 1

Also known as: Dispatcher base class type-erases via host virtual functions, while device kernels call the concrete type statically, removing GPU virtual calls

## Cases

### [idaholab/moose](../../analyses/idaholab__moose.md)

- Evidence: [framework/include/kokkos/base/KokkosDispatcher.h · DispatcherBase](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosDispatcher.h)
- Use in training: When running many kinds of reward/observation modules on GPU, select the type on host and launch static kernels instead of device virtual functions.
- Pitfalls: Estimated: each new object type adds template instances, increasing compile time

```
* Base class for Kokkos functor dispatcher.
* Used for type erasure so that the base class of functors can hold the dispatcher without knowing
```

