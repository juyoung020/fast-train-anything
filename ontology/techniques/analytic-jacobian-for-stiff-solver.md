# Automatically pass analytic Jacobians from motors/loads to implicit (LSODA/Radau/BDF) solvers (`analytic-jacobian-for-stiff-solver`)

- Category: `differentiation`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: If the motor and load provide an analytical Jacobian, pass automatically to implicit (LSODA/Radau/BDF) solvers

## Cases

### [upb-lea/gym-electric-motor](../../analyses/upb-lea__gym-electric-motor.md)

- Evidence: [src/gym_electric_motor/physical_systems/physical_systems.py · SCMLSystem.__init__ (calc_jacobian, HAS_JACOBIAN)](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/physical_systems.py), [src/gym_electric_motor/physical_systems/solvers.py · ScipySolveIvpSolver.set_system_equation ("Only Radau BDF and LSODA support the jacobian")](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/solvers.py), [src/gym_electric_motor/physical_systems/electric_motors/permanent_magnet_synchronous_motor.py · electrical_jacobian](https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/electric_motors/permanent_magnet_synchronous_motor.py)
- Use in training: For stiff systems (electrical time constant << mechanical time constant), supply the analytical expression instead of a finite-difference Jacobian

```
if calc_jacobian is None:
    calc_jacobian = self._electrical_motor.HAS_JACOBIAN and self._mechanical_load.HAS_JACOBIAN
```

