# Vectorize ODE components over a num_nodes axis and declare partials as diagonal sparse rows=cols=arange(nn) (`num-nodes-diagonal-partials`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Vectorize the ODE component along the num_nodes axis and declare partial derivatives as diagonal sparse with rows=cols=arange(nn)

## Cases

### [OpenMDAO/Aviary](../../analyses/OpenMDAO__Aviary.md)

- Evidence: [aviary/mission/energy_state/ode/range_rate.py · RangeRate.setup_partials (declare_partials rows=arange, cols=arange)](https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/mission/energy_state/ode/range_rate.py), [aviary/mission/energy_state/ode/energy_state_ODE.py · EnergyStateODE (num_nodes)](https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/mission/energy_state/ode/energy_state_ODE.py)
- Use in training: When producing teacher trajectories with trajectory optimization, declare node-independent ops with diagonal sparse derivatives
- Pitfalls: If the diagonal declaration is omitted, OpenMDAO allocates a dense Jacobian (node count squared)

```
arange = np.arange(self.options['num_nodes'])
self.declare_partials(..., rows=arange, cols=arange)
```

