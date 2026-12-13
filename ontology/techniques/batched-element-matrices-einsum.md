# Compute per-element local stiffness and transforms as a batched (element, 12, 12) einsum instead of a loop (`batched-element-matrices-einsum`)

- Category: `vectorization`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Per-element local stiffness and transforms as one batched (elem, 12, 12) einsum instead of a loop

## Cases

### [LSDOlab/aframe](../../analyses/LSDOlab__aframe.md)

- Evidence: [aframe/core/beam.py · Beam._transform](https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/beam.py), [aframe/core/beam.py · Beam._vectorized_transforms](https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/beam.py)
- Use in training: Same small matrix op per entity (element or env) as a single einsum with the batch axis first.

```
T_transpose = csdl.einsum(transforms, action='ijk->ikj')
T_transpose_K = csdl.einsum(T_transpose, local_matrices, action='ijk,ikl->ijl')
return csdl.einsum(T_transpose_K, transforms, action='ijk,ikl->ijl')
```

