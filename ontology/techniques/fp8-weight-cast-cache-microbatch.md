# During gradient accumulation quantize weights to FP8 only on the first micro-batch, reuse the cache afterwards (is_first_microbatch) (`fp8-weight-cast-cache-microbatch`)

- Category: `preprocessing-reduction`
- Bottleneck: `memory-bandwidth`, `preprocessing-cost`
- Repositories: 1

Also known as: During gradient-accumulation microbatches, quantize weights to FP8 only on the first microbatch and reuse the cache for the rest (is_first_microbatch)

## Cases

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- Evidence: [transformer_engine/pytorch/module/linear.py · _Linear.forward (update_workspace=is_first_microbatch)](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/pytorch/module/linear.py)
- Use in training: In gradient accumulation and multi-minibatch epochs (PPO), convert unchanged weights only once
- Pitfalls: Assumes weights do not change between optimizer steps - a wrong first-microbatch flag computes with stale weights
- Pitfalls: In CUDA Graph, branch on-device with the skip_fp8_weight_update tensor flag

```
update_ws = is_first_microbatch is None or is_first_microbatch
... update_workspace=update_ws, skip_update_flag=args.skip_fp8_weight_update, cache=args.cache_weight,
```

