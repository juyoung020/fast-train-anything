# Project gradients onto top-r SVD singular vectors, keep optimizer state in the low-rank space, refresh subspace every update_proj_gap (`gradient-lowrank-projection`)

- Category: `optimizer-design`
- Bottleneck: `memory-capacity`, `optimizer-state-memory`
- Repositories: 1

Also known as: Project gradients onto top-r SVD singular vectors, keep optimizer state in the low-rank space, refresh the subspace every update_proj_gap

## Cases

### [jiaweizzhao/GaLore](../../analyses/jiaweizzhao__GaLore.md)

- Evidence: [galore_torch/galore_projector.py · GaLoreProjector.project / project_back / get_orthogonal_matrix](https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/galore_torch/galore_projector.py), [galore_torch/adamw.py · AdamW.step](https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/galore_torch/adamw.py)
- Use in training: Use when full-parameter training is needed but Adam state memory is insufficient
- Pitfalls: Project onto the smaller dimension (right side if rows>=cols); state size min(m,n)xr
- Pitfalls: SVD is upcast to fp32 then cast back to the original dtype; expensive for large layers every refresh (default 200 steps)
- Pitfalls: When the subspace changes, old moments misalign with the new coordinates (implementation keeps them as is)

```
if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
    self.ortho_matrix = self.get_orthogonal_matrix(full_rank_grad, self.rank, type='right')
low_rank_grad = torch.matmul(full_rank_grad, self.ortho_matrix.t())
...
U, s, Vh = torch.linalg.svd(matrix, full_matrices = False)
B = Vh[:rank, :]
```

