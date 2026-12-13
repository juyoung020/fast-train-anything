# OpenRLHF/OpenRLHF — Ray+vLLM+DeepSpeed RLHF

## Overview
On the premise that "80% of RLHF time is generation", vLLM generation and DeepSpeed ZeRO-3 training are tied together with Ray actors. The code is small (about 60 Python files) and the asynchronous and colocated structures are easy to read.

## Speed claims
| Claim | Source |
|---|---|
| 80% of RLHF time is sample generation | README.md (conditions not stated) |

## Techniques
- **Hybrid engine** (rollout-sleep-offload): `--train.colocate_all --vllm.enable_sleep --ds.enable_sleep`. vLLM sleeps during training and `offload_deepspeed_states` during generation. empty_cache at every switch.
- **Asynchronous pipeline**: GenerateSamplesActor → Ray Queue → TrainingActor. The number of steps that can run ahead is limited by a `rollout_slots` token queue (`async_queue_size`). If filtering leaves an empty batch, the token is returned (deadlock prevention).
- **VLLMLock**: the only synchronization point that keeps generation and weight broadcast from overlapping (batch policy consistency).
- **Partial rollout**: `pause_generation(mode="keep")` → weight update → `resume_generation`. Long-tail responses do not block the update, at the cost of several policy versions in one response.
- **Prefix cache reset**: broadcast_to_vllm issues reset_prefix_cache asynchronously and waits after the transfer.
- **Ring attention**: HF FA2 is replaced through a ring_flash_attn adapter.

## Anti-patterns
Synchronous waiting for generation. Weight updates without clearing the prefix cache.

## Sources
- https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/README.md
- https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_trainer_async.py
- https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/ppo_actor.py
- https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/vllm_engine.py
- https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/ring_attn_utils.py
