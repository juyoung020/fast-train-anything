# Divergence-error PID timestep control + halve dt on non-finite (lax.cond) (`pid-adaptive-dt`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `numerical-drift`
- Repositories: 1

Also known as: PID time-step control based on divergence error + halve dt on non-finite values (lax.cond)

## Cases

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- Evidence: [solver/pure_functions/dt_controller.py · update_dt_pure](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/dt_controller.py)
- Use in training: In single-sim data generation, automatically shrink dt before blowup to cut restart cost.
- Pitfalls: In batched RL each instance gets a different dt, breaking synchronous stepping -> fixed dt is preferable

```
error = div_max - target_div
integral_new = jnp.maximum(-1.0, jnp.minimum(1.0, integral_new))  # anti-windup
factor = jnp.maximum(0.5, jnp.minimum(2.0, 1.0 + correction))
return jnp.lax.cond(div_is_valid, handle_valid_div, handle_invalid_div)
```

