# Estimate weights/KV (bytes per token × context)/compute buffers from GGUF header and command line (`kv-cache-memory-estimate`)

- Category: `diagnose`
- Bottleneck: `kv-cache-memory`, `memory-capacity`
- Repositories: 1

Also known as: Estimate weights / KV (bytes per token x context) / compute buffers from the GGUF header and command line

## Cases

### [shanselman/gputaskman](../../analyses/shanselman__gputaskman.md)

- Evidence: [src/gputaskman/llm.py · KV_TYPE_BYTES, kv_per_token, _LLAMA_BUF, _OLLAMA_BUF](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/llm.py)
- Use in training: When putting LLM-based policy and reward models on the same GPU, precompute KV cache = layers, heads, dtype and context to set batch and context caps.
- Pitfalls: If a runtime log (buffer size) exists, prefer that value over the estimate

```
elems = main.kv_bytes_per_token(1.0)  # K+V elements per token
v.kv_per_token = int(elems * (KV_TYPE_BYTES.get(ctk, 2) + KV_TYPE_BYTES.get(ctv, 2)) / 2)
```

