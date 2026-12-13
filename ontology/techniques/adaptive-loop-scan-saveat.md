# scan over the save-point axis; each interval a while_loop rejection loop + interpolation to hit save points exactly (`adaptive-loop-scan-saveat`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`, `recompilation`
- Repositories: 1

Also known as: The save-point axis is a scan, each interval is a while_loop rejection loop + interpolation to land exactly on the save point

## Cases

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- Evidence: [probdiffeq/_ivpsolve/solvers_via_adaptive_steps.py · solve_adaptive_save_at (advance, cond_fun, body_fun, flow.scan)](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_ivpsolve/solvers_via_adaptive_steps.py)
- Use in training: When putting adaptive integration inside jit, keep the output grid as a fixed-length scan and make only the inner step count variable
- Pitfalls: It accepts while_loop as an argument so it can be swapped for an equinox while_loop (reverse-differentiable version) (examples/D0_equinox_while_loop.py)

```
advanced = while_loop(cond_fun, body_fun, init)
(_solution, state), solution = flow.scan(advance, ..., xs)
```

