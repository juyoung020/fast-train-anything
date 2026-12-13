# Parameterize A in tridiagonal (modal) form to reduce variable count (`tridiagonal-state-parametrization`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `ill-conditioning`
- Repositories: 1

Also known as: Parameterize A in tridiagonal (modal) form to cut variable count

## Cases

### [JuliaControl/ControlSystemIdentification.jl](../../analyses/JuliaControl__ControlSystemIdentification.jl.md)

- Evidence: [src/pem.jl · newpem (trivec(A))](https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/pem.jl)
- Use in training: When learning linear state-space dynamics, use 3n-2 instead of n^2 parameters to lower condition number and optimization cost.
- Pitfalls: unidentifiable along tridiagonal-preserving similarity transforms (H singular) - covariance removes that direction via its orthogonal complement (pem_parameter_covariance docstring)

```
T.(zeroD ? [trivec(A); vec(B); vec(C); vec(K); vec(x0i)] : [trivec(A); vec(B); vec(C); vec(D); vec(K); vec(x0i)])
```

