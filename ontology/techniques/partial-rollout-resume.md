# Fixed rollout token budget; unfinished long trajectories stay buffered and continue in the next iteration (`partial-rollout-resume`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `straggler`, `tail-latency`
- Repositories: 2

Also known as: Fix the rollout token budget, keep unfinished long trajectories in a buffer and continue generating them in the next iteration / Pause in-flight generation while keeping the KV, then resume after the weight update (partial rollout)

## Cases

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- Evidence: [openrlhf/trainer/ray/vllm_engine.py · pause_generation / resume_generation](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/vllm_engine.py)
- Use in training: Keeps weight updates from being blocked while waiting for very long responses (the tail)
- Pitfalls: Tokens from several policy versions mix within one response -> importance correction needed

```
async def pause_generation(self):
    await self.llm.pause_generation(mode="keep")
async def resume_generation(self):
    await self.llm.resume_generation()
```

### [ref/moonshot](../../analyses/ref__moonshot.md)

- Evidence: [https://arxiv.org/abs/2501.12599 · Partial Rollouts](https://arxiv.org/abs/2501.12599)
- Use in training: In long-CoT RL, keep the longest response from deciding the iteration time.
- Pitfalls: The front part made with the previous policy can be dropped from the loss

