# Generated C API with three init paths: hotstart, coldstart, freshstart (`hotstart-coldstart-freshstart-api`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Three initialization paths in the generated C API - hotstart/coldstart/freshstart

## Cases

### [meco-group/impact](../../analyses/meco-group__impact.md)

- Evidence: [impact/mpc.py · {prefix}hotstart / {prefix}coldstart / {prefix}freshstart (generated C template)](https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py)
- Use in training: When calling MPC every step in a training loop, choose hot (previous solution) / fresh (nominal trajectory) / cold (dual reset) per situation.
- Pitfalls: hotstart copies the previous solution as is, without a shift (no time shift)
- Pitfalls: In export, hotstart_symbol is overwritten with MX(0,1) right after lam_g, so the dual (Lagrange multiplier) warm start is off

```
void {prefix}hotstart({prefix}struct* m) {{
  memcpy(m->x_initial_guess->data, m->x_opt->data, ...);
  memcpy(m->u_initial_guess->data, m->u_opt->data, ...);
  memcpy(m->hotstart_in, m->hotstart_out, ...);
}}
```

