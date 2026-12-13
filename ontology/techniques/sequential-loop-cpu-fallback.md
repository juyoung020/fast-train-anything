# Recursive (y[t] depends on y[t-1]) prediction is small vector ops dominated by GPU launch overhead: move inputs to CPU once, run in NumPy, return only results (`sequential-loop-cpu-fallback`)

- Category: `postprocessing-reduction`
- Bottleneck: `latency-bound`, `launch-overhead`
- Repositories: 1

Also known as: Recursive prediction (y[t] depends on y[t-1]) is small vector operations so GPU launch overhead dominates -> move the input to the CPU once, run with NumPy, and return only the result to the original device and namespace

## Cases

### [wilsonrljr/sysidentpy](../../analyses/wilsonrljr__sysidentpy.md)

- Evidence: [sysidentpy/narmax_base.py · BaseMSS._predict (requires_recursive_fallback) / _predict_on_cpu](https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/narmax_base.py)
- Use in training: For small sequential loops (recursive evaluation after a rollout, etc.), do not launch a kernel per step on the GPU - bring it down once to the CPU, or run the whole loop as one kernel.
- Pitfalls: 1-step prediction stays backend-native (parallelizable)
- Pitfalls: Equivalence: maximum difference 5.55e-16 versus CUDA (doc table)

```
Sequential NARX prediction (free-run and n-step-ahead) is inherently
recursive: y[t] depends on y[t-1].  Each iteration operates on a tiny
regressor vector, so GPU kernel-launch overhead dominates and makes the
loop slower than NumPy. ... Inputs are transferred
once, prediction runs on a shallow model copy, and the result is returned
in the caller's original namespace and device.
```

