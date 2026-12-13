# Keep step, lr, inv_scale as device tensors read by pointer so the optimizer is CUDA Graph capturable (no host scalars) (`graph-capturable-optimizer`)

- Category: `gpu-residency`
- Bottleneck: `gpu-idle`, `host-sync`, `launch-overhead`
- Repositories: 1

Also known as: Keep step, lr and inv_scale as device tensors that the kernel reads through pointers so the optimizer can be captured in a CUDA Graph (no host scalars)

## Cases

### [NVIDIA/apex](../../analyses/NVIDIA__apex.md)

- Evidence: [csrc/multi_tensor_adam.cu · AdamCapturableFunctor (const float* lr, const float* inv_scale, *step)](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_adam.cu), [apex/optimizers/fused_adam.py · FusedAdam(capturable=True)](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/apex/optimizers/fused_adam.py)
- Use in training: To capture the whole training step (forward, backward, optimizer) in one CUDA Graph, make scalar hyperparameters device tensors
- Pitfalls: With capturable, lr must be turned into a GPU tensor (fused_adam.py); a scheduler that uses host floats conflicts with the graph

```
beta1_correction = 1 - pow(beta1, *step);      // step read on the device
r_g[ii] = static_cast<MATH_T>(g[i]) * (*inv_scale);
if (*noop_gmem == 1) return;                    // skip via device flag on overflow (no host check)
```

