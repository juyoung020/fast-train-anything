# RPC controller for RL trainers: pause generation, abort/resume in-flight requests, update weights (`rl-generation-pause-weight-sync`)

- Category: `training-loop`
- Bottleneck: `communication`, `gpu-idle`
- Repositories: 1

Also known as: Controller for RL trainers - pause generation, abort/resume in-flight requests, weight-update RPC

## Cases

### [ModelTC/LightLLM](../../analyses/ModelTC__LightLLM.md)

- Evidence: [lightllm/server/httpserver/rl_controller.py · HttpRlController.pause_generation, continue_generation, _GenerationPauseGate](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/httpserver/rl_controller.py)
- Use in training: In async RL, swap only the policy weights without taking the inference server down, eliminating restart cost
- Pitfalls: Must decide whether requests arriving during a pause are dropped (abort) or made to wait (snapshot_and_abort_pending_requests)

