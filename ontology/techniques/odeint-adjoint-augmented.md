# odeint as a primitive; gradients by integrating the augmented state [y, vjp_y, vjp_t, vjp_args] backward (`odeint-adjoint-augmented`)

- Category: `differentiation`
- Bottleneck: `activation-memory`
- Repositories: 1

Also known as: odeint as a primitive; gradient integrates the augmented state [y, vjp_y, vjp_t, vjp_args] backward

## Cases

### [HIPS/autograd](../../analyses/HIPS__autograd.md)

- Evidence: [autograd/scipy/integrate.py · grad_odeint / augmented_dynamics](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/scipy/integrate.py)
- Use in training: O(1)-memory adjoint when learning continuous-time dynamics parameters.
- Pitfalls: re-integrates y backward — can diverge from the forward trajectory in stiff/chaotic systems

