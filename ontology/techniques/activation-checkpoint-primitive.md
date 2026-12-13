# checkpoint: drop forward intermediates and recompute in backward (memory-time tradeoff) (`activation-checkpoint-primitive`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`
- Repositories: 1

Also known as: checkpoint — drop forward intermediates and recompute in backward (memory↔time tradeoff)

## Cases

### [HIPS/autograd](../../analyses/HIPS__autograd.md)

- Evidence: [autograd/differential_operators.py · checkpoint](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/differential_operators.py)
- Use in training: When differentiating long rollouts end to end (BPTT, differentiable sim), segment checkpoints make memory scale less with horizon length.
- Pitfalls: runs forward once more in backward — about one extra forward of compute

```
def checkpoint(fun):
    def wrapped_grad(argnum, ans, args, kwargs):
        return make_vjp(fun, argnum)(*args, **kwargs)[0]
    wrapped = primitive(fun)
    defvjp_argnum(wrapped, wrapped_grad)
    return wrapped
```

