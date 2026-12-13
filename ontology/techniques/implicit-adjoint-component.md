# Linear system as an implicit component differentiated via adjoint (`implicit-adjoint-component`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Keep the linear system as an implicit component and differentiate with adjoint

## Cases

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- Evidence: [openaerostruct/aerodynamics/solve_matrix.py · SolveMatrix(om.ImplicitComponent).apply_nonlinear (R = A·Γ - rhs)](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/solve_matrix.py)
- Use in training: Do not unroll solve iterations for backprop - get gradients at a cost independent of the design-variable count from analytic partials of the residual R(x,u)=0 and the adjoint.

