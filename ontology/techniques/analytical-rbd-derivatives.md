# Analytic derivatives of dynamics algorithms (RNEA/ABA/contact dynamics derivatives, second order) (`analytical-rbd-derivatives`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Analytical derivatives of the dynamics algorithms (RNEA/ABA/contact-dynamics derivatives, second derivatives)

## Cases

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- Evidence: [include/pinocchio/algorithm/aba-derivatives.hpp · computeABADerivatives](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/algorithm/aba-derivatives.hpp), [include/pinocchio/algorithm/rnea-second-order-derivatives.hpp · ComputeRNEASecondOrderDerivatives](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/algorithm/rnea-second-order-derivatives.hpp), [include/pinocchio/src/algorithm/aba.hxx · data.oh[i] = data.oYcrb[i] * ov; // necessary for ABA derivatives](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/aba.hxx)
- Use in training: In trajectory optimization, differentiable sims and model-based RL, using analytical Jacobians instead of finite differences or generic AD cuts gradient cost to a few times the forward pass
- Pitfalls: The forward pass must store intermediate values for derivatives (oh, of, etc.), so Data grows

