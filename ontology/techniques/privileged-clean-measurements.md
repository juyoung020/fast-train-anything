# Feed noise-free privileged observations to the critic and noisy observations to the policy (`privileged-clean-measurements`)

- Category: `training-loop`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Sensor noise/latency in DeviceLayer processors; critic and reward use the privileged snapshot before processing

## Cases

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [third_party/reaf_sim/docs/user_guide/device_layer.rst · Modeling hardware imperfections & privileged critic state](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/docs/user_guide/device_layer.rst)
- Use in training: In asymmetric actor-critic, keep noise models in the device layer and unify sim/real policy inputs under the same keys.

