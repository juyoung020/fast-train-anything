# If the relative change of the first block residual between steps is below threshold, skip remaining blocks and add the cached residual (`first-block-residual-cache`)

- Category: `model-reduction`
- Bottleneck: `compute-bound`, `wallclock-eval-cost`
- Repositories: 1

Also known as: If the relative change of the first block's output residual between iteration steps is below a threshold, skip the remaining block computation and add the cached residual

## Cases

### [nunchux-ai/nunchaku](../../analyses/nunchux-ai__nunchaku.md)

- Evidence: [nunchaku/caching/fbcache.py · are_two_tensors_similar / apply_prev_hidden_states_residual](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/nunchaku/caching/fbcache.py)
- Use in training: In iterative computation where consecutive-step inputs are nearly equal (diffusion sampling, slowly changing observations), conditionally skip the expensive back-end computation
- Pitfalls: A result-changing approximation - quality must be verified per threshold
- Pitfalls: Writing is_similar as a Python if causes a host sync every step (inferred)

```
mean_diff = (t1 - t2).abs().mean()
mean_t1 = t1.abs().mean()
diff_ratio = mean_diff / mean_t1
is_similar = diff_ratio < threshold
```

