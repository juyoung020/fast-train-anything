# estimate_mfu: PaLM formula 6N + 12LHQT FLOPs/token vs A100 bf16 312 TFLOPS (`mfu-accounting`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 4

Also known as: Benchmark TPU v4 GPT configs by PaLM-defined MFU (observed throughput / theoretical peak) / MFU = tokens/s × (6N + 12·L·H·S) / theoretical FLOPS / Print MFU every step using a per-GPU-model theoretical FLOPS table / estimate_mfu — PaLM-style 6N + 12LHQT FLOPs/token, relative to A100 bf16 312 TFLOPS

## Cases

### [google/paxml](../../analyses/google__paxml.md)

- Evidence: [README.md · Benchmark on Cloud TPU v4](https://github.com/google/paxml/blob/29db6850c30b57c92a0bc9d324ee7f73f9e63add/README.md)
- Use in training: Compare tuning effects by MFU

### [huggingface/picotron](../../analyses/huggingface__picotron.md)

- Evidence: [picotron/utils.py · get_mfu](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/utils.py)
- Use in training: Standard formula for reporting transformer training speed (including attention term).
- Pitfalls: Theoretical FLOPS hardcoded to 989.5T (H100 dense BF16).

```
flops_per_token = 6 * num_params + 12 * num_layers * hidden_dim * seq_len
mfu = tokens_per_second * flops_per_token / theoretical_flops * 100
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [llmc/mfu.h · get_flops_promised](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/mfu.h)
- Use in training: Report speedups in both tokens/s and MFU to know where you stand relative to the ceiling.
- Pitfalls: Corrected by core count and clock, but may differ from the actual boost clock.

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- Evidence: [model.py · estimate_mfu](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py)
- Use in training: Log MFU alongside.

