# Wind field models as a W0-W3 fidelity ladder, validated stage by stage (`surrogate-fidelity-ladder`)

- Category: `model-reduction`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Keep wind-field models as a W0-W3 fidelity ladder and validate stage by stage

## Cases

### [GH-X-ST/Nausicaa](../../analyses/GH-X-ST__Nausicaa.md)

- Evidence: [03_Control/04_Scenarios/env_surrogate.py · W_LAYERS = ("W0", "W1", "W2", "W3") / lru_cache](https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/04_Scenarios/env_surrogate.py)
- Use in training: Train in cheap low-fidelity envs and validate climbing to high fidelity, checking the sim-to-real gap step by step.

