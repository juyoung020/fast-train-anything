# Precompile all Numba JIT functions with dummy inputs before entering the real-time loop (warm-up) (`jit-dummy-warmup`)

- Category: `jit-compilation`
- Bottleneck: `recompilation`, `tail-latency`
- Repositories: 1

Also known as: Precompile (warm up) all Numba JIT functions with dummy inputs before entering the real-time loop

## Cases

### [flight-test-engineering/PSim-RCAM](../../analyses/flight-test-engineering__PSim-RCAM.md)

- Evidence: [main.py · compile_numba_functions](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/main.py)
- Use in training: Before benchmarking, real-time control or initial rollouts of a JIT-based simulator, call once with real types to isolate the compile spike.
- Pitfalls: If dummy input dtype/shape (e.g. int vs float) differs from the real loop, recompilation happens in the main loop

```
def compile_numba_functions(acp:jitclass)->None:
    dummy_state = physics.FDMState()
    _ = physics.RCAM_model(dummy_state, acp)
```

