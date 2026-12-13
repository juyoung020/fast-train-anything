# runmat-org/runmat analysis (relevance: partial)
A MATLAB-syntax runtime (Rust, only path 3.6). Commit `6bd84db`. Read mostly accelerate and benchmarks. No quantitative speed claims in the repository were found (benchmark results are generated externally).

## Techniques
1. **Operation-chain fusion** `crates/runmat-accelerate/src/fusion*`: WGSL shader generation, with matmul and reduction boundaries separated. Admission observation is separated from kernel time.
2. **Calibrated cost-model automatic offload** `native_auto.rs::ThresholdConfig`: defaults of 1e-7 s per element on CPU and 2.5e-11 s per matmul FLOP, a small-batch decision (rule of ≤8 dimensions and ≥1M elements), calibration saved to disk and versioned.
3. **GPU-resident tracking** `fusion_residency.rs`.
4. **Multi-language identity benchmark** `benchmarks/.harness/run_suite.py`: regex parity, size sweep.

## Use in training
Automatic placement with small populations on the CPU and large ones on the GPU, fusing reward postprocessing, and tying parity to porting benchmarks.

## Sources
- https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/native_auto.rs
- https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/fusion_residency.rs
- https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/benchmarks/README.md
