# Global K U = F as a solve_linear graph node; design-variable gradients via reverse mode (adjoint) (`graph-adjoint-linear-solve`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Global K U = F as a graph solve_linear node, design-variable gradients via reverse mode (adjoint)

## Cases

### [LSDOlab/aframe](../../analyses/LSDOlab__aframe.md)

- Evidence: [aframe/core/frame.py · Frame.solve](https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/frame.py), [tests/test_gradients.py · test_gradients_match_finite_differences](https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/tests/test_gradients.py)
- Use in training: Make inner linear solves of structural/sim code a differentiable node so gradient cost is independent of design-variable count.
- Pitfalls: Global K is dense (dim x dim); memory and solve cost O(n^3) as node count grows (estimated)

```
self.U = U = csdl.solve_linear(self.K, self.F)
```

