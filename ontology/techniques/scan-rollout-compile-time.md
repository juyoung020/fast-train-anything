# Wrap rollout, GAE, epochs, and minibatches in jax.lax.scan instead of unrolled Python for loops to cut compile time (`scan-rollout-compile-time`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `python-overhead`, `recompilation`
- Repositories: 2

Also known as: Closed-loop multi-step rollout with keras.ops.scan / tf.while_loop instead of a Python loop / Wrap rollout, GAE, epochs and minibatches in jax.lax.scan instead of unrolling Python for loops to cut compile time

## Cases

### [tonegas/nnodely](../../analyses/tonegas__nnodely.md)

- Evidence: [src/nnodely/layers/loop.py · Loop.call / _shift_window](https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/src/nnodely/layers/loop.py)
- Use in training: When giving a multi-step prediction loss with a learned dynamics model, compile with scan without unrolling the horizon so graph size and trace time are independent of the horizon.
- Pitfalls: tf.while_loop takes the iteration count as a tensor - the horizon can become a runtime value but shape information is lost

```
The body runs through a backend loop primitive (tf.while_loop on
TensorFlow, keras.ops.scan on the others), so on TensorFlow and JAX the
... tracing and XLA compilation fast for long rollouts.
```

### [vwxyzjn/cleanrl](../../analyses/vwxyzjn__cleanrl.md)

- Evidence: [cleanrl/ppo_atari_envpool_xla_jax_scan.py · rollout (jax.lax.scan(step_once_fn, ..., max_steps)), compute_gae (scan reverse=True), update_ppo](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax_scan.py)
- Effect: claim: Similar training time and greatly reduced compile time; source: docs/rl-algorithms/ppo.md; conditions: cleanrl#328
- Use in training: Always write num_steps, epochs and minibatches loops as scan so the jit graph size is constant
- Pitfalls: Jitting a Python loop unrolls the graph by the step count so compilation gets long

```
(agent_state, episode_stats, next_obs, next_done, key, handle), storage = jax.lax.scan(
    step_once_fn, (agent_state, episode_stats, next_obs, next_done, key, handle), (), max_steps)
_, advantages = jax.lax.scan(compute_gae_once, advantages, (dones[1:], values[1:], values[:-1], storage.rewards), reverse=True)
```

