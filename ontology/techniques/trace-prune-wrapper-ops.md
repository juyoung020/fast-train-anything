# Record function calls, trace back from outputs, re-execute as a DAG without wrappers and unused ops (`trace-prune-wrapper-ops`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Record function calls, backtrack from outputs, and re-execute a DAG without wrappers and unused ops

## Cases

### [djl11/ivy](../../analyses/djl11__ivy.md)

- Evidence: [ivy/tracer/wrapping.py · _wrap_function_for_op_logging](https://github.com/djl11/ivy/blob/82b4d67c8d8af9af7ace1d7a02bac9770b50628e/ivy/tracer/wrapping.py), [ivy/tracer/graph.py · Graph.connect](https://github.com/djl11/ivy/blob/82b4d67c8d8af9af7ace1d7a02bac9770b50628e/ivy/tracer/graph.py), [ivy/tracer/source_gen.py · module](https://github.com/djl11/ivy/blob/82b4d67c8d8af9af7ace1d7a02bac9770b50628e/ivy/tracer/source_gen.py)
- Use in training: Trace env/policy code with multi-layer wrappers (abstraction layers) once into a function of raw ops only, removing Python overhead.
- Pitfalls: Cannot fully capture Python control flow or dynamic shapes (README Cons)
- Pitfalls: Links inputs/outputs by id (memory address); fragile with tensor reuse and in-place ops (presumed)

```
torch.nn.functional.linear = _wrap_function_for_op_logging(torch.nn.functional.linear, graph)
```

