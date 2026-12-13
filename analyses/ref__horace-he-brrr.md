# Reference document: Making Deep Learning Go Brrrr From First Principles (Horace He)

Source: https://horace.io/brrr_intro.html

## Key points
- Time is spent in one of three regimes: compute, memory movement (memory), and overhead. Decide which regime you are in first.
- A100 numbers: tensor cores 312 TFLOPS, non-matmul operations 19.5 TFLOPS, HBM 1.5 TB/s. You must do about 50 operations while reading one element to become compute bound.
- Fusion: running `x.cos().cos()` separately takes 4 global-memory round trips, and fused 2, so about 2x faster. Chains of pointwise operations get faster through fusion alone.
- In BERT, non-matmul operations are 0.2 % of FLOPs but take a large share of time because their throughput is 250~700x lower.
- Microbenchmark: time stays flat (memory bound) until about 64 multiplications per element. Peak 9.75 TFLOPS.
- Overhead: Python addition runs 32 million times per second, PyTorch operations on small tensors about 280 thousand per second. If the GPU catches up with the CPU queue, it idles. For diagnosis, if time does not grow linearly when you grow the batch, suspect overhead-bound. Remedies are CUDA Graphs, torch.compile and scripting.
- Diagnostic metrics: % of peak FLOPS; look at overhead with a flame graph.

## Linked techniques
- elementwise-chain-fusion → gpu-mode__lectures.yaml
- roofline-analysis → jax-ml__scaling-book.yaml
