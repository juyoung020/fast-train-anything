# CPU post-processes while the GPU runs forward(N) and sample(N) (`overlap-cpu-schedule-gpu-forward`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `host-sync`, `python-overhead`
- Repositories: 2

Also known as: While the GPU runs batch N, the CPU schedules batch N+1, with next input tokens taken directly from a GPU buffer (FutureMap) / While the GPU runs forward(N) and sample(N), the CPU runs post-process(N-1)→launch_sample(N)→schedule(N+1)→launch_forward(N+1); in-flight prefill chunks precomputed by cache length

## Cases

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- Evidence: [doc/inference_deployment_qa.md · Asynchronous scheduling (zero-overhead batch scheduler)](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md), [csrc/engine/scheduler.hpp · scheduler](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/csrc/engine/scheduler.hpp)
- Use in training: In RL rollout/training loops, overlap logging, post-processing and next-batch prep with GPU execution offset by one step.
- Pitfalls: When scheduling the next step the previous step's results (confidence) are not available — the CPU sets only the total budget and GPU kernels recompute per-request lengths.

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- Evidence: [python/sglang/srt/managers/scheduler.py · Scheduler.event_loop_overlap, Scheduler.init_overlap](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/scheduler.py), [python/sglang/srt/managers/overlap_utils.py · resolve_forward_inputs](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/overlap_utils.py)
- Use in training: In RL rollout and environment-step loops, hide next-step preparation (Python) behind the current GPU compute, and use actions from the GPU buffer directly as the next input
- Pitfalls: The next batch is built before the CPU knows the previous batch's result, so termination judgment is one step late (enable_skip_finishing_decode)
- Pitfalls: To remove the round trip of fetching sampled tokens to the CPU and uploading again, the next input must be made by a GPU index gather

```
def event_loop_overlap(self):
    """A scheduler loop that overlaps the CPU processing and GPU computation."""
...
batch.input_ids = future_map.output_tokens_buf[batch.req_pool_indices]
```

