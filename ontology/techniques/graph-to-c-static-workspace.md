# Generate C from a graph with preallocated arg/res/work structs, no malloc (`graph-to-c-static-workspace`)

- Category: `codegen`
- Bottleneck: `memory-capacity`, `python-overhead`
- Repositories: 1

Also known as: Generate C from the graph - arg/res/work structs preallocated, no malloc

## Cases

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- Evidence: [src/archimedes/_core/_codegen/_codegen.py · codegen](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_codegen/_codegen.py), [src/archimedes/_core/_codegen/_templates/c_api.c.j2 · {{ function_name }}_step](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_codegen/_templates/c_api.c.j2)
- Use in training: Export trained policies, filters and plant models as allocation-free C for MCU/HIL to guarantee real-time steps
- Pitfalls: State update is a manual copy such as arg.state = res.state_new
- Pitfalls: float32 can be generated with float_type but accuracy validation is up to the user

```
_Static_assert(sizeof(arg_t) == input_size * sizeof(float_type),
    "Non-contiguous arg struct; please enable -fpack-struct or equivalent.");
...
return func(kernel_arg, kernel_res, work->iw, work->w, 0);
```

