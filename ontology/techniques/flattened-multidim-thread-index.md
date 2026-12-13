# Recover multi-dimensional indices from a 1D thread id via per-dimension strides (element × qp × component etc.) (`flattened-multidim-thread-index`)

- Category: `kernel-structure`
- Bottleneck: `low-occupancy`
- Repositories: 1

Also known as: Recover a multi-dimensional index (element×qp×component etc.) from a 1D thread id via per-dimension strides

## Cases

### [idaholab/moose](../../analyses/idaholab__moose.md)

- Evidence: [framework/include/kokkos/base/KokkosThread.h · Thread](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosThread.h)
- Use in training: Fill multi-axis work like env×agent×sensor in one flat launch to raise GPU occupancy.

```
return (tid / _strides[dim]) % _dims[dim];
```

