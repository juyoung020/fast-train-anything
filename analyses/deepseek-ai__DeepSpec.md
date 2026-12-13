# deepseek-ai/DeepSpec — speculative decoding draft training
Training and evaluation of DSpark (arXiv 2607.05147), DFlash and Eagle3 draft models.
- **precomputed-teacher-cache**: target outputs are stored offline as shards + a packing index (Qwen3-4B about 38TB) → no teacher forward in a training step.
- **async-prefetch-overlap**: `CUDAPrefetcher`: a background thread next() + dedicated-stream non_blocking H2D, `wait_stream` + `record_stream`.
- **narrow-dtype-h2d-widen-on-gpu**: input_ids are widened to int64 on the GPU.
Source: https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/data/cuda_prefetcher.py
