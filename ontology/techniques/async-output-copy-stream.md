# Launch sampled tokens with copy_to_host_async and proceed to the next step; detokenize on a separate thread one step late (`async-output-copy-stream`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `host-sync`, `pcie-transfer`, `postprocessing-cost`
- Repositories: 2

Also known as: Copy output GPU->CPU on a separate stream with pinned memory non_blocking, confirming readiness with events / Launch copy_to_host_async on sampled tokens first and proceed to the next step; detokenization runs one step behind on a separate thread

## Cases

### [AI-Hypercomputer/JetStream](../../analyses/AI-Hypercomputer__JetStream.md)

- Evidence: [jetstream/core/orchestrator.py · _generate_thread: sampled_tokens.copy_to_host_async()](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/jetstream/core/orchestrator.py)
- Use in training: Move reward/log device values to host asynchronously and consume them on the next iteration

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [vllm/v1/worker/gpu/async_utils.py · AsyncOutput.__init__](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/worker/gpu/async_utils.py)
- Use in training: Hide the previous step's result copy while the scheduler prepares the next step (the same for retrieving rollout results)
- Pitfalls: The wait_stream order must be kept so the copy stream moves only values computed on the main stream

```
with stream(copy_stream, main_stream):
    copy_stream.wait_stream(main_stream)
    ... v.to("cpu", non_blocking=True)
    self.copy_event.record(copy_stream)
```

