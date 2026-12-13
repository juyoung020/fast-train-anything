# Apply latency, noise and dropout as substep-rate command/measurement processors on batched tensors (domain randomization on GPU) (`substep-processor-pipeline`)

- Category: `training-loop`
- Bottleneck: `preprocessing-cost`, `python-overhead`
- Repositories: 1

Also known as: Apply latency, noise and dropout on batched tensors via substep-rate command/measurement processors (domain randomization on GPU)

## Cases

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [third_party/reaf_sim/docs/user_guide/device_layer.rst · Substep loop (StochasticSubstepCommands / StochasticSubstepMeasurements)](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/docs/user_guide/device_layer.rst)
- Use in training: Inject sim2real noise as batched tensor ops, not CPU wrappers
- Pitfalls: Processor state advances only in on_substep (convention that measurement read functions do not mutate state)

