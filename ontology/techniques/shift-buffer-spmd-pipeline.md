# PP as one SPMD loop: stage-dim state buffer sharded on a mesh axis, shifted right by one each iteration (jnp.pad) + where to inject input (`shift-buffer-spmd-pipeline`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `gpu-idle`
- Repositories: 1

Also known as: Shift a state buffer sharded on the pipeline-stage mesh axis right by one each iteration (jnp.pad) + where to inject inputs → PP as one SPMD loop, iterations = M+S-1

## Cases

### [google/praxis](../../analyses/google__praxis.md)

- Evidence: [praxis/layers/pipeline.py · LayerwiseShardablePipelined (stream_io, num_circular_repeats, enable_bubble_grad_skipping)](https://github.com/google/praxis/blob/ed80fc4dae7dcbbd243c45ca971064cca8c949b6/praxis/layers/pipeline.py)
- Use in training: PP in JAX with a single scan and no separate runtime
- Pitfalls: polluting_bubbles_with_nan can verify bubble input contamination
- Pitfalls: stream_io also shards inputs across stages to save memory

```
shifted_state = jnp.pad(state, [[1, 0], ...])[:-1]
stages_in = jnp.where(in_mask, padded_input[i],  shifted_state)
```

