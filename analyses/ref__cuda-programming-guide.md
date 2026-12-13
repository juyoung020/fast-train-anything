# Reference document: CUDA C++ Programming Guide — a map of the performance-related sections

Source: https://docs.nvidia.com/cuda/cuda-c-programming-guide/ (section numbers of the 2026 restructured edition)

## Sections with register- and memory-level tricks
- 4.11 Asynchronous Barriers: `cuda::barrier` / mbarrier. Separate arrive and wait and count transaction bytes. The basis of the TMA producer/consumer.
- 4.12 Pipelines: producer_acquire/commit and consumer_wait/release of `cuda::pipeline`. A multistage asynchronous-copy ring.
- 4.13 Asynchronous Data Copies: `cp.async` (LDGSTS, global→smem without going through registers), TMA (cp.async.bulk.tensor).
- 4.15 L2 Cache Control: access policy window (persisting), `cudaLimitPersistingL2CacheSize`. Pins frequently used buffers in L2.
- 4.2 CUDA Graphs: turns many small kernel launches into a single graph launch, reducing launch and CPU overhead and GPU idle.

## Linked techniques
- multistage-async-copy-pipeline → Bruce-Lee-LY__cuda_hgemm.yaml (URL evidence)
- warp-specialized-producer-consumer → pranjalssh__fast.cu.yaml, gau-nernst__learn-cuda.yaml
