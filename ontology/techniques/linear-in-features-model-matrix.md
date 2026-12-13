# Evaluate motor ODE as one product of a constant matrix (built on parameter change) and feature vector (ω, i, u, ω·i) (`linear-in-features-model-matrix`)

- Category: `memory-layout`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Evaluate the motor ODE as one product of a constant matrix built once on parameter change and a feature vector (omega, i, u, omega·i)

## Cases

### [upb-lea/gym-electric-motor](../../analyses/upb-lea__gym-electric-motor.md)

- Evidence: [src/gym_electric_motor/physical_systems/electric_motors/permanent_magnet_synchronous_motor.py · PermanentMagnetSynchronousMotor._update_model](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/electric_motors/permanent_magnet_synchronous_motor.py), [src/gym_electric_motor/physical_systems/electric_motors/synchronous_motor.py · SynchronousMotor.electrical_ode](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/electric_motors/synchronous_motor.py)
- Use in training: Folding dynamics with parameter randomization into constant matrices in advance makes batching (batched matrix multiply) and GPU porting easy
- Pitfalls: The feature vector is newly built with np.array on every call (a small allocation)

```
self._model_constants = np.array([
  #  omega,  i_d,  i_q, u_d, u_q,  omega*i_d,  omega*i_q
  [ 0, -mp['r_s'], 0, 1, 0, 0, mp['l_q'] * mp['p']], ...])
return np.matmul(self._model_constants, np.array([omega, state[I_SD], state[I_SQ], u_dq[0], u_dq[1], omega*state[I_SD], omega*state[I_SQ]]))
```

