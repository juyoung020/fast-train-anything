# AI-Hypercomputer/maxdiffusion
## Techniques
- **Serialized executable cache** (https://github.com/AI-Hypercomputer/maxdiffusion/blob/b77ecf7db673a09846ea05dbfe033bfb412e6f64/src/maxdiffusion/aot_cache.py): even a persistent compilation cache costs several seconds per start for tracing, lowering and hashing, so the executable itself is stored. Signature = array shape/dtype + treedef + static values; Python scalars are keyed by type only (shared with guidance 3.0/4.0).
- **Fused RMSNorm+RoPE+transpose kernel** (https://github.com/AI-Hypercomputer/maxdiffusion/blob/b77ecf7db673a09846ea05dbfe033bfb412e6f64/src/maxdiffusion/kernels/fused_rmsnorm_rope_pallas.py): because of the (8,128) tile, the transpose is a physical relayout rather than a bitcast. Exact mode is 0 ULP; fused mode is one pass.
- **XLA TPU flag bundle**: async collective fusion, LHS rerun, etc. (README).
- **Latent cache**: tfrecord.
## Anti-patterns
First step 137~142 s vs 36 s normally: compile time must be measured separately.
