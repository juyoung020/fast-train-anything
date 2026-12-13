# Regex-patch generated code to insert solver runtime/state statistics structs and early return on QP failure (`inject-solver-runtime-stats`)

- Category: `diagnose`
- Bottleneck: `correctness-risk`, `measurement-error`
- Repositories: 1

Also known as: Patch generated code with regexes to insert solver run-time/status statistics structs and early return on QP failure

## Cases

### [meco-group/impact](../../analyses/meco-group__impact.md)

- Evidence: [impact/mpc.py · MPC.patch_codegen](https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py)
- Use in training: Do not use the generated solver as a black box - get the solve time and failure code back together and filter failed samples out of training data.
- Pitfalls: clock() is process CPU time, so with multiple threads or waiting it differs from wall clock
- Pitfalls: Depends on generated-code string patterns, so it can break when the CasADi version changes (includes per-version patches such as a fmax bug workaround)

```
if ("return 0;" in line ...) and fun_context=="solver":
    s = "\tend_t = clock();\n"
    s+= "\tCASADI_PREFIX(stats).runtime = (casadi_real)(end_t - start_t) / CLOCKS_PER_SEC;\n"
...
if qp_error_on_fail: ... line = "if (flag) return -100;\n" + line
```

