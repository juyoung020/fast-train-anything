# JIT CasADi helper functions (-O3, ccache gcc) (`casadi-jit-helper-functions`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`, `recompilation`
- Repositories: 1

## Cases

### [jgillis/fatrop_demo](../../analyses/jgillis__fatrop_demo.md)

- Evidence: [fatrop_nlpsol.py · #options["jit"] = True; "jit_options": {"flags": ["-O3"],"compiler": "ccache gcc"}](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py)
- Use in training: In data-generation loops solving the same OCP thousands of times, JIT CasADi functions (dynamics, Jacobian, Hessian) to C to remove interpretation overhead, and use ccache to avoid recompiling on restart.
- Pitfalls: Commented out in the demo. jit_temp_suffix=False is needed so filenames are fixed and ccache can reuse them

```
#options["jit"] = True
#options["jit_temp_suffix"] = False
#options["jit_options"] = {"flags": ["-O3"],"compiler": "ccache gcc"}
```

