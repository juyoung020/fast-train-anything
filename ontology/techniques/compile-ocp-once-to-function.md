# Convert the OCP to a function once via to_function, removing per-cycle set_value+solve rebuild cost (`compile-ocp-once-to-function`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Functionalize the OCP once with to_function to remove the per-period set_value+solve reconstruction cost

## Cases

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- Evidence: [alvik_mpc_tutorial/mpc.py · MPCSolver._build_function](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/alvik_mpc_tutorial/mpc.py)
- Use in training: When calling MPC/trajectory optimization every step as an in-environment teacher or reward calculator, build the OCP once as a fixed function and call it by changing only the arguments.
- Pitfalls: grid="control" repeats the last column so inputs are not independent. Control inputs must be sampled with grid="control-" (N columns)
- Pitfalls: Automatic fallback to the solve() path for cases where to_function does not work

```
backend="function" compiles the OCP once via to_function() and warm-starts from the
previous solution (cheap, receding-horizon). backend="solve" calls set_value()+solve()
every cycle (simple, more per-call work).
```

