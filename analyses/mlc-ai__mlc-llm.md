# mlc-ai/mlc-llm — compiler-based general LLM deployment

## Overview
The model is built as a TVM Relax graph and lowered through the stage-by-stage passes of `compiler_pass/pipeline.py`: (1) graph fusion and dispatch (Triton, cuBLAS, FT dequantization epilogue, add+RMSNorm), (2) TIR lowering (LegalizeOps, FuseOps, FuseTIR), (3) TIR fusion (dequantize+matmul+elementwise, dequantize+take), (4) dlight default schedule + LowBatchGemvSpecialize, (5) VM lowering (static memory planning, CUDA Graph rewrite, IPC all-reduce rewrite, KillAfterLastUse).

## Techniques
- **Dequantization fusion**: FuseDequantizeMatmulEwise and others: the fp16 weights are not written back to HBM.
- **Per-batch-range schedules**: batch ≤2 → LowBatchGEMV(2), ≤8 → (4), otherwise Matmul. Put into a single kernel with a thread-invariant If.
- **Static memory planning + CUDA Graph**: StaticPlanBlockMemory → RewriteCUDAGraph → AttachCUDAGraphAllocInitFunc.
- **Two-stage softmax**: (sum, max) per vocabulary chunk, then normalization.
- **jump-forward**: commit strings determined by the grammar without decoding, retokenize within MAX_ROLLBACK_TOKENS.

## Use in training
- For policy inference with nearly fixed shapes, use the compiler's static memory planning + graph. Keep a separate schedule just for small batches.

## Sources
- https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/pipeline.py
- https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/low_batch_specialization.py
- https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/fuse_dequantize_matmul_ewise.py
- https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/attach_softmax_with_temperature.py
- https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/cpp/serve/engine_actions/batch_jumpforward.cc
