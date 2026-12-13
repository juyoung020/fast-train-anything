# Orthogonalize tensor-parallel sharded matrices: distributed Frobenius norm all_reduce, duplicated/distributed modes (`tensor-parallel-newton-schulz`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `compute-bound`
- Repositories: 1

Also known as: Orthogonalization of tensor-parallel-sharded matrices - distributed Frobenius norm all_reduce, duplicated/distributed modes

## Cases

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- Evidence: [emerging_optimizers/orthogonalized_optimizers/muon_utils.py · newton_schulz_tp](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/orthogonalized_optimizers/muon_utils.py), [emerging_optimizers/orthogonalized_optimizers/muon_utils.py · distributed_normalize_p2](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/orthogonalized_optimizers/muon_utils.py)
- Use in training: Apply Muon to TP-sharded QKV and MLP weights (Megatron Core integration).
- Pitfalls: Distributed mode must shard along the small (orthogonalization) dimension - sharding along the long dimension wastes compute
- Pitfalls: Small-norm inputs underflow in the fp32 sum of squares -> normalize_in_double

```
x_sq = x.double() if normalize_in_double else x
x_sq_sum = (x_sq * x_sq).sum()
torch.distributed.all_reduce(x_sq_sum, op=ReduceOp.SUM, group=group)
```

