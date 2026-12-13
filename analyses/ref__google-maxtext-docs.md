# Reference document: MaxText optimization documents (2fd863b)
(The maxtext repository record was written by another agent; here are the document techniques that were not in that record)
- FSDP prefetch: W(k+1) AG ‖ layer k, unroll=2 double buffer, all_gather(to="reduced"), peak of 2 layers in fwd / 3 in bwd / 4 with delayed RS. Remote layer inputs go to a pinned_host buffer with asynchronous DMA.
- Delayed RS: overlaps the dW(k) RS with the recomputation of k-1.
- Batch splitting in 8 stages: DeepSeek-V3 64 chips −12.6%, 1024 chips −23.5%, combine stall 13.9→2 ms (−86%).
- Communication offload: v7x SparseCore (SC0=EP, SC1=FSDP), v5p/v6e continuation fusion. Scoped VMEM limits: v5e 64M, v6e 128M, v7x 64M.
- Low precision: int8 on v6e and below, fp8_full on v7x (qwix).
- Data: output only the previous step's loss to prevent synchronization, and measure the loader alone with synthetic data at the target step time.
- Elastic training: elastic_retry in the same process, discard half-written checkpoints with a commit_success marker, skip recompilation.
- Emergency checkpoint: size ≈ parameters × 12B, ramdisk = 2×(size/host) + 10~15%.
- DiLoCo: outer Nesterov SGD.
Connected techniques: cross-layer-fsdp-prefetch, deferred-grad-reduce-scatter, sparsecore-collective-offload, dual-microbatch-comm-overlap, in-process-elastic-retry, multi-tier-emergency-checkpoint, diloco-outer-nesterov-sync
