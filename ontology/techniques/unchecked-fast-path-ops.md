# Separate checked public APIs from unchecked fast_* hot-path functions (`unchecked-fast-path-ops`)

- Category: `training-loop`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Separate the checked public API from the unchecked fast_* hot-path functions

## Cases

### [PINA-org/PINA](../../analyses/PINA-org__PINA.md)

- Evidence: [pina/_src/core/operator.py · fast_grad, fast_div, fast_laplacian vs grad, div, laplacian](https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/core/operator.py)
- Use in training: Call only the verified fast path for loss computation inside the training loop
- Pitfalls: Vector outputs repeat autograd.grad per component (create_graph=True) - backward passes proportional to the component count

```
Unlike ``grad``, this function performs no internal checks on input and
output tensors. ... It is designed to enhance computation speed.
```

