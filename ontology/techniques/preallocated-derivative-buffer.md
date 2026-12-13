# Create derivative vector buffer on first call, write slices in place afterwards (`preallocated-derivative-buffer`)

- Category: `memory-layout`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Build the derivative-vector buffer on the first call and write into slices in place afterwards

## Cases

### [upb-lea/gym-electric-motor](../../analyses/upb-lea__gym-electric-motor.md)

- Evidence: [src/gym_electric_motor/physical_systems/physical_systems.py · SCMLSystem._system_equation (_system_eq_placeholder)](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/physical_systems.py)
- Use in training: So that the RHS function does not create a new array on every call (Python, CPU sim)
- Pitfalls: It returns the same buffer, so a caller that keeps it gets it overwritten (scipy copies immediately)

```
self._system_eq_placeholder[: self._load_deriv_size] = self._mechanical_load.mechanical_ode(...).ravel()
self._system_eq_placeholder[self._load_deriv_size :] = self._electrical_motor.electrical_ode(...).ravel()
```

