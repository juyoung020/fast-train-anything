# Per-rank blocks as views of one flat 64B-aligned buffer, single all_gather_into_tensor (`flat-comm-buffer-views`)

- Category: `memory-layout`
- Bottleneck: `communication`, `launch-overhead`
- Repositories: 1

Also known as: Map per-rank blocks as views of a single 64B-aligned flat buffer for one all_gather_into_tensor

## Cases

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- Evidence: [distributed_shampoo/distributor/shampoo_ddp_distributor.py · DDPDistributor._split_local_dist_buffers](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py), [distributed_shampoo/distributor/shampoo_ddp_distributor.py · DDPDistributor.update_params](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py)
- Use in training: Bundle into one contiguous buffer instead of a collective per tensor to cut comm launches.
- Pitfalls: Excludes all_gather from compilation via @torch.compiler.disable (PT2 functional collectives unsupported)

```
buffer.split(blocked_param.numel() * get_dtype_size(communication_dtype))[0]
      .view(communication_dtype).view(blocked_param.shape)
```

