# Gauss-Newton tangent for forward Newton, exact tangent for adjoint (`gauss-newton-forward-exact-adjoint`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

## Cases

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [src/warp_wrapper/core/fast_assembly.py · skip_d2P / hessian kernel (Dirichlet-active point only)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/fast_assembly.py)
- Use in training: When learning policies/designs through differentiable sims, use a cheap approximate Jacobian for the forward solve and the exact Jacobian for backprop.
- Pitfalls: An approximate tangent only changes Newton convergence speed, but adjoint gradients need the exact tangent to be error-free

