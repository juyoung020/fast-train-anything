# Run the conditional and unconditional classifier-free guidance (CFG) passes as one doubled batch (`batched-cfg-doubling`)

- Category: `vectorization`
- Bottleneck: `launch-overhead`
- Repositories: 1

Also known as: Evaluate classifier-free guidance (CFG) conditional and unconditional passes as one doubled batch

## Cases

### [meco-group/campd](../../analyses/meco-group__campd.md)

- Evidence: [src/campd/models/diffusion/model.py · ContextTrajectoryDiffusionModel.forward_with_cond_scale](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py)
- Use in training: For computations that call the same network twice with different inputs (two values, self/opponent observations), concatenate on the batch axis and evaluate at once.
- Pitfalls: If cond_scale==1 the unconditional path is skipped entirely

```
uncond_context = context.null()
context_total = context.concat_batch(uncond_context)
x_total = torch.cat((x, x), dim=0)
pred_total = self.network(x_total, time_total, context_total)
```

