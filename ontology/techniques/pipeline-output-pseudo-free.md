# Free pipeline outputs sent downstream by shrinking .data to one element; call the C++ autograd engine directly to bypass shape checks (`pipeline-output-pseudo-free`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`
- Repositories: 1

Also known as: Free memory by replacing the .data of output tensors sent to the next stage with 1 element, and call the C++ autograd engine directly to bypass the shape check

## Cases

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/pipeline_parallel/schedules.py · deallocate_output_tensor / custom_backward](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/pipeline_parallel/schedules.py)
- Use in training: For outputs where only grad_fn is needed, drop the data to cut in-flight activation memory in the pipeline.
- Pitfalls: No freeing effect for view tensors (assertion).

```
assert out._base is None, "counter-productive to free a view of another tensor."
out.data = torch.empty((1,), device=out.device, dtype=out.dtype)
...
Variable._execution_engine.run_backward(tensors=(output,), grad_tensors=(grad_output,), ...)
```

