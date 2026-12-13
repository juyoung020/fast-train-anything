# Generate training samples (PDE solutions) on the fly on GPU with Warp kernels: no disk I/O or CPU preprocessing (`on-gpu-data-generation`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `pcie-transfer`, `preprocessing-cost`
- Repositories: 1

Also known as: Generate training samples (PDE solutions) on the fly on the GPU with Warp kernels - no disk I/O or CPU preprocessing

## Cases

### [NVIDIA/physicsnemo](../../analyses/NVIDIA__physicsnemo.md)

- Evidence: [physicsnemo/datapipes/benchmarks/darcy.py · Darcy2D.generate_batch](https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/datapipes/benchmarks/darcy.py)
- Use in training: In surrogate training, keep the data-generating sim on the same GPU and feed tensors directly per batch
- Pitfalls: Host sync via inf_residual.numpy() at every convergence check - reduced by iterations_per_convergence_check

```
for color in (0, 1):
    wp.launch(kernel=darcy_mgrid_rbsor_batched_2d, dim=multigrid_dim, inputs=[..., color, omega])
```

