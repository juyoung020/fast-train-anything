# torch.compile(fullgraph=True, dynamic=False) forbids graph breaks and dynamic-shape recompiles (`torch-compile-fullgraph`)

- Category: `jit-compilation`
- Bottleneck: `launch-overhead`, `memory-roundtrip`, `python-overhead`, `recompilation`
- Repositories: 3

Also known as: Block- and function-level torch.compile (repeating blocks instead of the whole model) - cuts compile time and reuses the same graph / One line of torch.compile(model)

## Cases

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [train_gpt.py · main (torch.compile(model, dynamic=False, fullgraph=True))](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/train_gpt.py)
- Use in training: Wrap fixed-shape training steps in fullgraph so graph breaks surface as errors.
- Pitfalls: coordinate_descent_tuning banned because compile takes 30 min (train_gpt.py comment).

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- Evidence: [train.py · compile = True / torch.compile(model)](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py)
- Effect: claim: ~250 → 135 ms/iter; source: README.md; conditions: GPT-2 124M, PyTorch 2.0 nightly
- Use in training: First step for any PyTorch training.
- Pitfalls: Recommend --compile=False when running on CPU (README).

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- Evidence: [torchtitan/distributed/local_compile.py · Function-scoped torch.compile registration](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/local_compile.py)
- Effect: claim: FSDP 5,762 -> FSDP+compile 6,667 TPS/GPU, memory 82.4->77.0 GiB; source: docs/benchmarks/llama3_h100_202412_torchtitan.md; conditions: Llama 3.1 8B, 8xH100
- Use in training: For models with repeated identical blocks, compile one block and reuse it.

