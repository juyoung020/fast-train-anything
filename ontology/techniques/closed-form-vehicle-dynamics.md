# Dynamics as closed-form one-step models such as kinematic bicycle and delta models (collisions: BVH candidates + OBB) (`closed-form-vehicle-dynamics`)

- Category: `integrator-solver`
- Bottleneck: `algorithmic-complexity`
- Repositories: 2

Also known as: Bicycle model, delta dynamics, action discretizer / Dynamics as closed-form single steps like kinematic bicycle and delta models (collisions via BVH candidates + OBB)

## Cases

### [Emerge-Lab/gpudrive](../../analyses/Emerge-Lab__gpudrive.md)

- Evidence: [src/dynamics.hpp · forwardKinematics, forwardBicycleModel](https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/dynamics.hpp)
- Use in training: Simplify dynamics only to the fidelity the training goal needs to minimize step cost
- Pitfalls: collision response is non-physical (detection only) — choose the fidelity the task allows

```
const float beta{std::atan(0.5f * tanDelta)};
const float w{v * std::cos(beta) * tanDelta / size.length};
```

### [waymo-research/waymax](../../analyses/waymo-research__waymax.md)

- Evidence: [waymax/dynamics/bicycle_model.py · InvertibleBicycleModel](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dynamics/bicycle_model.py)
- Use in training: A kinematic model is enough for driving RL - minimal step cost

