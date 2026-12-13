# Apply eltwise, sum, binary, and scale via post-ops attributes right before accumulator store (store_accumulators_apply_post_ops) (`epilogue-fusion`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-bandwidth`, `memory-roundtrip`
- Repositories: 7

Also known as: Apply activation in the GEMM output stage with relu/relu6/leaky relu flags / Apply bias and ReLU6-style min/max clamps on registers in the GEMM epilogue / Apply eltwise, sum, binary and scale just before the accumulator store with the post-ops attribute (store_accumulators_apply_post_ops) / Attach bias and GELU (and backward dGELU) to GEMM via cuBLASLt epilogues / Epilogue fusion - scale, bias, activation and auxiliary outputs directly from accumulator registers (EVT visitor tree) / Fuse SwiGLU/sReLU/Amax/quantization into the GEMM epilogue (amax for the next layer's FP8 scale computed inside the GEMM) / Generate by attaching elementwise ops after a GEMM template to the template's store stage

## Cases

### [NVIDIA/cudnn-frontend](../../analyses/NVIDIA__cudnn-frontend.md)

- Evidence: [python/cudnn/gemm/cutedsl/dense/swiglu · GEMM + SwiGLU](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/python/cudnn/gemm/cutedsl/dense/swiglu), [python/cudnn/gemm/cutedsl/dense/amax · GEMM + Amax](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/python/cudnn/gemm/cutedsl/dense/amax)
- Use in training: Removes the separate pass that reads amax in FP8 training.

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [include/cutlass/epilogue/fusion/operations.hpp · LinCombPerRowBiasEltActAux](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/epilogue/fusion/operations.hpp), [include/cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp · FusionCallbacks](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp)
- Use in training: Finish chains like Linear+bias+GELU in one GEMM to eliminate activation round-trips
- Pitfalls: The epilogue writes coalesced through smem, so the smem budget is shared with the mainloop

```
struct LinCombPerRowBiasEltAct ...      // D = act(alpha*acc + beta*C + bias)
struct LinCombPerRowBiasEltActAux ...   // + auxiliary output of the pre-activation value (for backward)
```

### [PaddlePaddle/Paddle-Lite](../../analyses/PaddlePaddle__Paddle-Lite.md)

- Evidence: [lite/backends/arm/math/packed_sgemm.cc · sgemm_prepacked_8x12 (flag_act)](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/arm/math/packed_sgemm.cc)
- Use in training: Linear+activation in one kernel

```
int flag_act = 0x00;  // relu: 1, relu6: 2, leakey: 3
```

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- Evidence: [source/backend/cpu/arm/arm64/MNNPackedMatMul.S · MNNPackedMatMul (postParameters)](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/backend/cpu/arm/arm64/MNNPackedMatMul.S)
- Use in training: Fuse policy MLP Linear+activation into one kernel; intermediate tensors never hit memory

```
cbz x4, Start
ld1 {v5.4s}, [x4]
dup v6.4s, v5.s[2] // Min Value
dup v7.4s, v5.s[3] // Max Value
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [llmc/matmul.cuh · matmul_cublaslt (cublasLtEpilogue_t, gelu_fusion)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/matmul.cuh)
- Use in training: Write Linear->bias->activation in one GEMM epilogue to remove intermediate tensor round trips.
- Pitfalls: train_gpt2.cu defaults to gelu_fusion=0 (comment: off for now). Recheck accuracy and speed when enabling.

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/kernel/templates/triton_mm.py.jinja · store_output](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/kernel/templates/triton_mm.py.jinja), [torch/_inductor/config.py · epilogue_fusion](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- Use in training: Policy-network Linear+activation+residual as one GEMM kernel - automatic when a Triton template is chosen in max-autotune mode
- Pitfalls: Recomputes indices (rm, rn) before the epilogue to free registers during the accumulator loop - risk of spills again if the epilogue is long

```
# rematerialize rm and rn to save registers
rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(INDEX_DTYPE)
rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
mask = (idx_m < M) & (idx_n < N)
# inductor generates a suffix
{{store_output(("idx_m", "idx_n"), "acc", "mask", val_shape=("BLOCK_M", "BLOCK_N"))}}
```

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- Evidence: [doc/functional_api/programming_model/attributes_post_ops.md · post-ops](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/functional_api/programming_model/attributes_post_ops.md), [src/cpu/x64/brgemm/jit_brgemm_kernel.cpp · store_accumulators_apply_post_ops](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp)
- Use in training: Linear+bias+ReLU of a CPU inference policy in one kernel
- Pitfalls: Unsupported combinations run without fusion (or with the reference implementation) - the docs warn 'fusion is meaningless if slow'

```
The operation fusion typically reduces the memory bandwidth pressure hence leading to higher performance.
```

