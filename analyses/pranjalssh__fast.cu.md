# pranjalssh/fast.cu — beating cuBLAS with H100 BF16 GEMM (worklog code)

## Overview
Code in which one person wrote an H100 BF16 GEMM from scratch in 12 steps (matmul_1~12.cuh) and surpassed cuBLAS. Paired with the blog "Outperforming cuBLAS on H100: a Worklog" (https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog). The final kernel contains all the Hopper-specific tricks (TMA, mbarrier, wgmma, setmaxnreg, cluster multicast, persistent kernel, stmatrix epilogue), making it the shortest textbook of a GEMM that goes down to the register and memory hierarchy. It also has a 10-step GB300 NVFP4 ladder and a strict benchmark mode.

## Speed claims
| Target | Value | Baseline | Condition |
|---|---|---|---|
| BF16 GEMM N=4096 | 763 TFLOPS | cuBLAS 716 | H100, fp32 accumulation |
| BF16 GEMM N=8192 | 808 TFLOPS | cuBLAS 795 | H100 |
| int sum 2^30 | 3240 GB/s | cub 3193 GB/s | H100 |

## Techniques
### 1. TMA + mbarrier producer/consumer (warp-specialized-producer-consumer)
- Bottleneck: HBM latency and idle tensor cores.
- Implementation: one thread of warpgroup 0 puts A/B tiles into a QSIZE-stage ring with `cp.async.bulk.tensor.3d` and registers the byte count with `mbarrier.arrive.expect_tx`. Consumer warpgroups wait for full with `mbarrier.try_wait.parity`, and arrive at empty after computing.
- Pitfall: tiles wider than 64 columns are possible only with a 3D tensor map (64, row, col/64) (the author's comment "Hope this gets documented"). The phase bit p is flipped on every lap of the ring.

### 2. setmaxnreg register redistribution (warpgroup-register-reallocation)
The producer is cut to 24~32 (`setmaxnreg.dec`) and the consumers raised to 160~256 (`setmaxnreg.inc`). An m64n256 fp32 accumulator takes 128 registers per thread, so without this it would spill.

### 3. wgmma asynchronous tensor core (wgmma-async-warpgroup-mma)
Issued with `wgmma.mma_async.m64n256k16.f32.bf16.bf16` using shared-memory descriptors (address>>4, LBO 16, SBO 1024, bit 62 = 128B swizzle). ScaleD=0 is given as a template argument only for the first k, removing the accumulator-initialization branch at compile time. `wgmma.fence` → several wgmma → `commit_group` → `wait_group 0`.

### 4. Cluster TMA multicast (tma-multicast-cluster)
CLUSTER_M×CLUSTER_N blocks read the same A-row/B-column tile only once with `.multicast::cluster` and write it to the smem of several SMs at the same time. Consumers arrive at the empty barrier of another CTA with `mapa.shared::cluster`.

### 5. Persistent kernel + Hilbert order table (persistent-tile-scheduler, l2-tile-rasterization-swizzle)
Grid = number of SMs (132). The host builds a per-SM tile list (up to 128) along a Hilbert curve and uploads it to the GPU, and blocks fetch from it with `schedule.next()`. Neighboring tiles are close in time, raising L2 reuse. NVFP4 r9 is an order table that even considers L2 side ownership.

### 6. stmatrix + TMA store epilogue (stmatrix-tma-epilogue)
After converting the accumulator fp32→bf16, write to smem padded by 8 elements per consumer with `stmatrix.m8n8.x4.trans`, and after a named barrier (`bar.sync id,128`), one thread does the TMA store. A comment cites the PTX documentation that the wgmma accumulator layout and the stmatrix layout coincide in BF16.

### 7. Sum reduction (warp-shuffle-reduction)
int4 vector load + Batch accumulations per thread + `__shfl_down_sync` warp reduction + warp sums into 32 smem slots → last-warp reduction + atomicAdd. 1.5% faster than cub.

### 8. Benchmark protocol (interleaved-ab-measurement)
NVFP4: input rotation, 5-pair rounds alternating the order of ours/cuBLASLt, an SM-clock-pinned 1305MHz mode, a 60-second sustained mode, and a mode that flushes the 256MiB L2 for each measurement. Accuracy and determinism checks before measurement are mandatory.

## Verification and measurement
- H100: element-wise comparison with cuBLAS results (the first run is the warm-up), cudaEvent 8-run average.
- NVFP4: accuracy and determinism gate on every run, then benchmark, `--check-only`.

## Anti-patterns
- The tensor-map and schedule tables are handled with a size cache + assert, so it fails at once at other sizes. When putting it into training code, use a per-shape cache dictionary.

## Use in training
In training where the policy and value networks are large (width ≥ 1024) and GEMM dominates, this structure (TMA ring + wgmma + redistribution) is the upper bound. For small MLPs (width 64~256), the megakernel and register residency come before tensor cores.

## Sources
- https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh
- https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/sum.cu
- https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/README.md
- https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul.cu
