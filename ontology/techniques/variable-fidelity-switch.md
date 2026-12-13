# Switch the same model between quasi-steady (low fidelity) and unsteady rVPM (high fidelity) (`variable-fidelity-switch`)

- Category: `model-reduction`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

## Cases

### [byuflowlab/FLOWUnsteady](../../analyses/byuflowlab__FLOWUnsteady.md)

- Evidence: [src/FLOWUnsteady_simulation_types_quasisteady.jl · quasi-steady sim type](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_simulation_types_quasisteady.jl), [src/FLOWUnsteady_vehicle_vlm_quasisteady.jl · QVLMVehicle](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_vehicle_vlm_quasisteady.jl)
- Use in training: Low fidelity for early training and bulk exploration, high fidelity for validation and fine-tuning, same interface

