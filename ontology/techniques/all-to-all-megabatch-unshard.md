# Gather and distribute sharded matrix batches with one all-to-all, each rank computes a different whole matrix (`all-to-all-megabatch-unshard`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `compute-bound`
- Repositories: 1

Also known as: Gather+distribute a bundle of sharded matrices with one all-to-all and compute whole, different matrices on each rank

## Cases

### [microsoft/dion](../../analyses/microsoft__dion.md)

- Evidence: [dion/megabatch_base.py · megabatch_orthogonalize_async](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/megabatch_base.py)
- Use in training: When doing whole-matrix operations (orthogonalization, Shampoo preconditioning) on FSDP-sharded weights, cut communication volume and redundant compute with all-to-all instead of a full all-gather replica.
- Pitfalls: The matrix count must be zero-padded to a multiple of world_size and the shard length padded to ceil(global/ws) so all_to_all sizes are uniform
- Pitfalls: A single stack+unflatten removes the Python overhead of stacking world_size times

```
input_chunks = list(torch.stack(U_work).unflatten(0, (world_size, per_rank)).unbind(0))
work = dist.all_to_all(output_chunks, input_chunks, group=pg, async_op=True)
yield; work.wait()
full_matrices = torch.cat(output_chunks, dim=comm_dim)
full_matrices = muon_update_newton_schulz(full_matrices, ...)
work = dist.all_to_all(recv_chunks, split_chunks, group=pg, async_op=True)
```

