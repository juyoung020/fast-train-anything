# Commit measurements to persistent contiguous output buffers so returned tensor addresses stay fixed across steps and resets; partial resets update only reset envs (`persistent-output-buffers`)

- Category: `postprocessing-reduction`
- Bottleneck: `memory-roundtrip`, `postprocessing-cost`
- Repositories: 1

Also known as: Commit measurements into persistent contiguous output buffers so returned tensor addresses stay fixed across steps/resets; on partial reset update only reset envs' measurements

## Cases

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [third_party/reaf_sim/docs/user_guide/device_layer.rst · Device lifecycle (Measurements are committed into persistent contiguous output buffers)](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/docs/user_guide/device_layer.rst), [third_party/reaf_sim/reaf/simulation/torch/_src/core/device_layer.py · DeviceLayer](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/device_layer.py)
- Use in training: Fixed-address observation buffers plug directly into CUDA graph capture and policy input, no per-step tensor allocation
- Pitfalls: Substep measurements are zero-copy views of sim state, so processors must not modify in place; copy to record

