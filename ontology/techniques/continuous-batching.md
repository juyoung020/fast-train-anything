# In-flight batching with a capacity scheduler (MaxUtilization / GuaranteedNoEvict / Static) (`continuous-batching`)

- Category: `scheduling-batching`
- Bottleneck: `kv-cache-memory`, `low-occupancy`, `tail-latency`
- Repositories: 3

Also known as: In-flight batching - capacity schedulers (MaxUtilization / GuaranteedNoEvict / Static) / Iteration-level (step) scheduling - finished requests are removed immediately and new requests are slotted into the next step / Step-level continuous batching

## Cases

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- Evidence: [cpp/tensorrt_llm/batch_manager/capacityScheduler.cpp · MaxUtilizationScheduler::operator(), StaticBatchScheduler](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/batch_manager/capacityScheduler.cpp)
- Use in training: In a rollout generator, choose the policy for admitting requests based on KV headroom
- Pitfalls: MaxUtilization pauses (preempts) the most recently started request when KV runs short

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- Evidence: [python/sglang/srt/managers/scheduler.py · Scheduler.get_next_batch_to_run](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/scheduler.py)
- Use in training: Generate rollouts of different lengths without a tail

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [vllm/v1/core/sched/scheduler.py · Scheduler.schedule](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/sched/scheduler.py)
- Use in training: In RL rollout generation with ragged lengths, do not idle the GPU waiting for the longest sample
- Pitfalls: If KV blocks run short a running request must be preempted, and handling the in-progress output of a preempted request is complicated

```
# There's no "decoding phase" nor "prefill phase" in the scheduler.
# Each request just has the num_computed_tokens and
# num_tokens_with_spec. ...
# At each step, the scheduler tries to assign tokens to the requests
# so that each request's num_computed_tokens can catch up its
# num_tokens_with_spec.
```

