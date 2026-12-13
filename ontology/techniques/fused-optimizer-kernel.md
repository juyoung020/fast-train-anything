# Fuse Adam m/v/p updates, bias correction, weight decay, and gradient unscale into one load/store per element (ILP 4) (`fused-optimizer-kernel`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-bandwidth`
- Repositories: 3

Also known as: Elementwise Triton fused update that reads params, grads, and momentum once and writes once / Fuse Adam's m, v, p update, bias correction, weight decay and gradient inverse scaling into one load/store per element (ILP 4) / torch.optim.AdamW(fused=True) — update all params in one fused kernel

## Cases

### [NVIDIA/apex](../../analyses/NVIDIA__apex.md)

- Evidence: [csrc/multi_tensor_adam.cu · AdamFunctor (ILP=4, r_g/r_p/r_m/r_v registers)](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_adam.cu)
- Use in training: The optimizer step is purely memory-bound - the ceiling is fusing 4 reads and 3 writes per element into one kernel
- Pitfalls: Vector-load path (is_aligned) only when aligned - otherwise scalar

```
#define ILP 4
for (i_start = 0; i_start < n && i_start < chunk_size; i_start += blockDim.x * ILP) {
  MATH_T r_g[ILP], r_p[ILP], r_m[ILP], r_v[ILP];   // 4 elements each in registers, independent instructions hide latency
```

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- Evidence: [model.py · configure_optimizers (use_fused)](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py)
- Use in training: Fewer optimizer launches for models with many parameter tensors.

### [lucidrains/lion-pytorch](../../analyses/lucidrains__lion-pytorch.md)

- Evidence: [lion_pytorch/triton.py · update_fn_kernel](https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/triton.py)
- Use in training: For bandwidth-bound elementwise optimizers, bytes read/written is the time — merge ops into one kernel for a single HBM round trip.
- Pitfalls: autotune runs the same kernel many times, so in-place tensors must be restored with restore_value=['p_ptr','exp_avg_ptr'] — otherwise params are updated multiple times during tuning
- Pitfalls: Shares diff=exp_avg−grad to turn two lerps into 2 FMAs (update=β1·diff+grad, exp_avg=β2·diff+grad)
- Pitfalls: One kernel per tensor — many small tensors mean launch overhead; the foreach version may be better then

```
p = p * (1 - lr * wd)
diff = exp_avg - grad
update = diff * beta1 + grad
can_update = update != 0
update_sign = tl.where(update > 0, -lr, lr)
p = p + update_sign * can_update
exp_avg = diff * beta2 + grad
```

