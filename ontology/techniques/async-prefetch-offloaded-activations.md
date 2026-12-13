# Keep CPU-offloaded calibration intermediates in pinned memory and (`async-prefetch-offloaded-activations`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `memory-capacity`, `pcie-transfer`
- Repositories: 1

Also known as: Keep calibration intermediates offloaded to the CPU in pinned memory, with one background thread uploading the next batch non_blocking on a dedicated H2D stream + event, and the compute stream using wait_event + record_stream

## Cases

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- Evidence: [src/llmcompressor/pipelines/cache.py · IntermediatesCache.iter_prefetch](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/pipelines/cache.py)
- Use in training: Keep replay and calibration buffers that do not fit on the GPU in CPU memory and upload the next batch overlapped with compute to remove GPU idle
- Pitfalls: Backends that cannot submit operations thread-safely, like MPS, fall back to the synchronous path
- Pitfalls: Shared tensors keep an onload->offload map so the offloaded copy is made only once
- Pitfalls: Without record_stream the prefetched tensor can be freed before compute

```
# Without this, both threads default to the null stream (stream 0) which serializes
# all operations and prevents any overlap.
self._prefetch_stream = torch.Stream()
with ThreadPoolExecutor(max_workers=1) as executor:
    future = executor.submit(_fetch_and_record, batch_index + 1)
    compute_stream.wait_event(event)
    self._record_stream(current, compute_stream)
```

