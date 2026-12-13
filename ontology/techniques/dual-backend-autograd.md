# NumPy/PyTorch dual backend (Backend protocol) preserving autograd in the same code (`dual-backend-autograd`)

- Category: `differentiation`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Preserve autograd in the same code with a NumPy/PyTorch dual backend (Backend protocol)

## Cases

### [sandialabs/pyapprox](../../analyses/sandialabs__pyapprox.md)

- Evidence: [packages/pyapprox/src/pyapprox/util/backends/protocols.py · Backend](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/util/backends/protocols.py), [packages/pyapprox/src/pyapprox/util/backends/torch.py · TorchBkd](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/util/backends/torch.py)
- Use in training: Keep surrogate and estimator code as one set and switch to the torch backend for differentiation only when gradients are needed.
- Pitfalls: Backend-abstraction calls add overhead on small operations (inferred)

