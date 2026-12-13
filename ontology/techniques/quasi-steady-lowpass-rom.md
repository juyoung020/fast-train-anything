# Replace unsteady dynamics with steady solution + first-order low-pass (exponential weighting) (`quasi-steady-lowpass-rom`)

- Category: `model-reduction`
- Bottleneck: `compute-bound`, `iteration-count`
- Repositories: 1

Also known as: Replace unsteady dynamics with a steady solution + a first-order low-pass (exponential weighting)

## Cases

### [sandialabs/UnsteadyKineticRotorDynamics.jl](../../analyses/sandialabs__UnsteadyKineticRotorDynamics.jl.md)

- Evidence: [src/UnsteadyKineticRotorDynamics.jl · _filter_outputs! (prev .= prev .* w .+ cur .* (1-w))](https://github.com/sandialabs/UnsteadyKineticRotorDynamics.jl/blob/73faed7239206b012e98d62e2f5787abe978d0b8/src/UnsteadyKineticRotorDynamics.jl), [docs/src/theory.md · Low-Pass Filter (w = exp(-dt / tau_near), tau_dim = tau * Rtip / V_wake_old)](https://github.com/sandialabs/UnsteadyKineticRotorDynamics.jl/blob/73faed7239206b012e98d62e2f5787abe978d0b8/docs/src/theory.md)
- Use in training: Make training sim steps cheap with a steady lookup/solution + first-order lag instead of an expensive unsteady aerodynamic model.
- Pitfalls: The two time constants (tau_near, tau_far) are empirical parameters that need calibration - comparison against physical validation data is not in the repo
- Pitfalls: Being of the form w=exp(-dt/tau) it is stable even for large dt (an unconditionally stable exponential integration) - in exchange accuracy is tied to the quality of the steady solution

```
prev_Np .= prev_Np .* w .+ cur_Np .* wp
```

