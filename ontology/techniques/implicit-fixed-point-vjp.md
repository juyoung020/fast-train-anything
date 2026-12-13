# Register fixed-point iteration as a primitive; backward is an adjoint fixed-point iteration (no unrolled storage) (`implicit-fixed-point-vjp`)

- Category: `differentiation`
- Bottleneck: `activation-memory`, `iteration-count`
- Repositories: 1

## Cases

### [HIPS/autograd](../../analyses/HIPS__autograd.md)

- Evidence: [autograd/misc/fixed_points.py · fixed_point / fixed_point_vjp](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/misc/fixed_points.py)
- Use in training: When differentiating inner iterative solves (equilibrium, trim, DEQ), solve the adjoint at the solution instead of storing the unrolled iterations on the tape.
- Pitfalls: backward fixed point must also converge (same tol)

```
def fixed_point_vjp(ans, f, a, x0, distance, tol):
    def rev_iter(params):
        a, x_star, x_star_bar = params
        vjp_x, _ = make_vjp(f(a))(x_star)
        return lambda g: vs.add(vjp_x(g), x_star_bar)
```

