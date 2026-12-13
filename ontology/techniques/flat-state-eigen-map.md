# Controller internal state (filters, adaptive gain matrices) in one flat vector, viewed as matrices via Eigen::Map, passed to odeint at once (`flat-state-eigen-map`)

- Category: `memory-layout`
- Bottleneck: `memory-roundtrip`
- Repositories: 1

Also known as: Keep controller internal state (filters, adaptive gain matrices) in one flat vector, view as matrices via Eigen::Map, pass to odeint at once

## Cases

### [andrealaffly/ACSL-flightstack](../../analyses/andrealaffly__ACSL-flightstack.md)

- Evidence: [src/control/mrac/mrac.cpp · MRAC constructor (Eigen::Map references) / assignSystemToDxdt](https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/src/control/mrac/mrac.cpp)
- Use in training: Pack multiple matrix/vector states into one contiguous buffer to handle integration, serialization, and GPU transfer in one go.
- Pitfalls: Index offsets managed manually; risk of errors when adding state

```
// Assign to elements [23:40] of 'dxdt' --> 'K_hat_x_dot_translational'
this->assignElementsToDxdt(this->csim_.K_hat_x_dot_translational, dxdt, current_index);
```

