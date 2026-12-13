# Compile all shapes statically at first; mark only dimensions that failed guards as dynamic and recompile once (`static-then-dynamic-recompile`)

- Category: `jit-compilation`
- Bottleneck: `recompilation`
- Repositories: 1

Also known as: Compile every shape statically at first, mark only the dimensions shaken by a guard failure as dynamic, and recompile once

## Cases

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_dynamo/config.py · automatic_dynamic_shapes / assume_static_by_default / recompile_limit](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_dynamo/config.py)
- Use in training: Mark the last minibatch size and variable episode lengths with mark_dynamic from the start or pad them to prevent recompilation storms
- Pitfalls: Exceeding recompile_limit (8) silently falls back to eager - catch it with fail_on_recompile_limit_hit
- Pitfalls: .item() is a graph break unless capture_scalar_outputs

```
# With this flag enabled, we always compile a frame as fully static for the first time, and, if we fail
# any guards due to wobbles in shape, we recompile with *all* the wobbled shapes as being marked dynamic.
recompile_limit = 8
accumulated_recompile_limit = 256
```

