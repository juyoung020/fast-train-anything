# Scalar parameter updates in one multi-tensor-apply fused kernel (_fused_adamw_) (`multi-tensor-fused-optimizer-step`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-roundtrip`, `python-overhead`
- Repositories: 2

Also known as: Scalar-parameter updates in a single multi-tensor-apply fused kernel (_fused_adamw_) / Update the whole parameter list at once with torch._foreach_* (foreach path)

## Cases

### [facebookresearch/schedule_free](../../analyses/facebookresearch__schedule_free.md)

- Evidence: [schedulefree/adamw_schedulefree.py · AdamWScheduleFree.step (group['foreach'])](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py)
- Use in training: Reduce optimizer kernel launches for models with many parameter tensors.
- Pitfalls: foreach uses grouped kernels instead of one kernel per tensor but still reads/writes memory once per op — slower than full fusion (_fused_*)

### [microsoft/dion](../../analyses/microsoft__dion.md)

- Evidence: [dion/scalar_opts.py · adamw_update_foreach](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/scalar_opts.py)
- Use in training: Update hundreds of small tensors (biases, norms) in one launch.
- Pitfalls: docstring: one fused kernel instead of a chain of six _foreach_* calls

