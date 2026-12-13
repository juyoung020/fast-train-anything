# Sobolev loss fitting output sensitivity (derivative) data via random-direction JVPs (`sobolev-jvp-loss`)

- Category: `differentiation`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Sobolev loss fitting output-sensitivity (derivative) data via random-direction JVPs

## Cases

### [llnl/professor](../../analyses/llnl__professor.md)

- Evidence: [src/professor/mltrainer.py · output_and_losses (forward_jacobian_vector_product, sobolev_loss)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- Use in training: If the simulator provides adjoint sensitivities, add derivative terms to surrogate training to raise accuracy at the same sample count. One JVP instead of the full Jacobian.
- Pitfalls: Cannot be combined with --compile or dataset type 3 (ValueError).

```
direction = torch.randn(data.shape[0], n_sensitivity_inputs, device=device) * direction_scale
tangent[:, :n_sensitivity_inputs, 0, 0] = direction
output, output_derivative = forward_jacobian_vector_product(model, data, tangent)
```

