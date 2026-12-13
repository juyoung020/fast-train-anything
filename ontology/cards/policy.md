# card: policy

Runs actor and critic forward passes during rollout, forward and backward passes during minibatch updates, and action sampling. Time goes to launch overhead on small RL MLPs during rollout and GEMM memory or tensor-pipe throughput during large-batch updates.

## Design decisions

### Fusion and kernel selection
Fuse small MLPs across all layers on-chip and route large layers to cuBLASLt based on batch size and width.
- `kernel-fusion` — Use when layer weights and activations fit on-chip so all MLP layers execute in one kernel.
- `fused-parallel-projection` — Use when actor logits and critic value share an input and concatenate into one output projection.
- `batch-size-kernel-switch` — Use when rollout (n_env) and update (minibatch) sit in different roofline regimes and benefit from distinct kernels.

### Layout and activation memory
Store weights in kernel read order inside the arena and save only the minimal activations backward needs.
- `offline-weight-repack` — Use when a fused MLP consumes tiled weights that stay packed across optimizer updates.
- `shared-memory-stencil-cache` — Use when block-shared weights, biases, or obs-norm statistics are reused across a tile of environments.
- `min-cut-fusion-boundary-remat` — Use when recomputing cheap elementwise activations during backward moves fewer bytes than storing them.

### Precision and logits
Run hidden layers on tensor cores in low precision while keeping policy heads and softmax numerically accurate.
- `fp32-lm-head-rl-precision` — Use when low-precision hidden layers feed action logits or value heads that need fp32 precision for L1/L2 parity.
- `exp2-softmax-decomposition` — Use when discrete action sampling or log-prob kernels compute softmax and logsumexp in registers.
- `tf32-cudnn-autotune` — Use when large fp32 layers run through gemm_lt and TF32 stays inside recorded low-precision tolerance.

### Tiling and launch shape (B5)
Specialize layer dimensions at compile time and choose tile shapes that fill full SM waves.
- `compile-time-dims` — Use when network widths are fixed by the contract and template constants enable full loop unrolling.
- `l2-tile-rasterization-swizzle` — Use when large GEMMs miss in L2 across thread blocks and CTA swizzling improves weight reuse.
- `wave-quantization-tile-select` — Use when minibatch GEMMs leave partial last waves on the GPU.

### Register budget and async staging (B3)
Pipeline global-to-smem weight loads and cap register usage when occupancy falls.
- `multistage-async-copy-pipeline` — Use when large-layer GEMMs overlap async global-to-smem copies with tensor-core math.
- `register-cap-sweep` — Use when a fused MLP spills registers to local memory or runs below target occupancy.

## Built in
Skeleton: SoA boundary buffers (`soa_buffers`), captured graph (`single_graph`), LTO release flags (`release_build`). Parts: fused small MLP (`fused_mlp`), cuBLASLt GEMM (`gemm_lt`), 128-bit tiles (`tile`), reductions (`reduce`), Philox RNG (`philox`).

## More
`tfa onto search "fused small MLP shared memory weights"` for everything else; `tfa card policy --all` for all 161 ids.

## Reference (161 techniques)

### memory-saving (48)
- selective-activation-recompute — When activation memory is the bottleneck, try selective recompute before full recompute. (repos: 8, evidence: NVIDIA/Megatron-LM)
- liveness-buffer-reuse — In Python training loops, drop references to large intermediate tensors right after last use (repos: 8, evidence: Lightning-AI/lightning-thunder)
- cpu-offload-optimizer — When GPU memory is slightly short, offload only the needed fraction instead of everything to minimize CPU step time. (repos: 4, evidence: pytorch/ao)
- rollout-sleep-offload — Splitting GPUs into training and generation leaves one side idle, so share the same GPU and use it alternately (repos: 4, evidence: OpenRLHF/OpenRLHF)
- static-memory-arena-planning — Instead of allocating temp buffers every training step, fix arena offsets once via lifetime analysis (repos: 4, evidence: mit-han-lab/tinyengine)
- activation-checkpoint-cpu-offload — Selective recomputation by default; if short, full or CPU offload for only some layers. (repos: 3, evidence: hiyouga/LlamaFactory)
- recompute-in-backward — For memory-heavy intermediates (N^2), store only statistics (LSE) and recompute in backward (repos: 3, evidence: Dao-AILab/flash-attention)
- scan-microbatch-accumulation — Split large PPO minibatches to fit in memory. (repos: 3, evidence: google-deepmind/optax)
- optimizer-step-in-backward — In single-GPU pretraining, never hold all gradients at once (repos: 2, evidence: jiaweizzhao/GaLore)
- quantized-optimizer-state — In full fine-tuning and policy training, cut optimizer state from fp32 8 bytes to 2 bytes per parameter (repos: 2, evidence: pytorch/ao)
- activation-offload-saved-tensor-hooks — Push activation peaks to CPU RAM for long context when checkpointing is not enough (repos: 2, evidence: huggingface/trl)
- deterministic-address-host-offload — Keep large tables with predictable addresses (embeddings, lookups) on host and prefetch during earlier layers' compute. (repos: 2, evidence: deepseek-ai/DeepInfer)
- mmap-weights-low-memory — On low-memory boards, open large policies/replay via mmap to avoid OOM (repos: 2, evidence: alibaba/MNN)
- rematerialize-to-peak-memory — Reduce microbatch activation memory with recomputation in pipeline parallelism (repos: 2, evidence: openxla/shardy)
- sequential-layer-calibration-offload — Handle calibration/distillation of models larger than one GPU's memory via layer-wise streaming (repos: 2, evidence: IST-DASLab/sparsegpt)
- chunked-entropy-recompute — In RL with an entropy bonus or monitoring, bound the logit-size peak by the chunk size (repos: 1, evidence: verl-project/verl)
- dequant-scratch-buffer-reuse — In QLoRA, reuse one max-size buffer instead of newly allocating a bf16 weight tensor per layer (repos: 1, evidence: unslothai/unsloth)
- ema-on-cpu-async — Take the evaluation EMA copy off the GPU. (repos: 1, evidence: ref/deepseek)
- fixed-buffer-chunked-ep — Prevents OOM from EP receive buffers exploding due to routing skew early in MoE training. (repos: 1, evidence: ByteDance-Seed/Triton-distributed)
- grad-in-forward-inplace — Compute gradients of the final loss layer directly in forward to eliminate saved activations and the backward kernel (repos: 1, evidence: linkedin/Liger-Kernel)
- inplace-depthwise-channel-buffer — For channel-independent ops (normalization, depthwise, elementwise), do not allocate a separate output buffer - update in place + a temp … (repos: 1, evidence: mit-han-lab/tinyengine)
- oom-adaptive-microbatch — Automatically find the maximum microbatch per GPU. (repos: 1, evidence: mosaicml/composer)
- patch-based-inference — If activation memory in the front of a high-resolution observation encoder is the bottleneck, stream spatial tiles all the way … (repos: 1, evidence: mit-han-lab/tinyengine)
- pipeline-output-pseudo-free — For outputs where only grad_fn is needed, drop the data to cut in-flight activation memory in the pipeline. (repos: 1, evidence: NVIDIA/Megatron-LM)
- save-rstd-recompute-norm — Cut normalization-layer activation memory from a hidden array to 1 float per row (repos: 1, evidence: unslothai/unsloth)
- weight-size-bisect-chunking — Models exceeding device memory are split by weight size and loaded sequentially (repos: 1, evidence: apple-aiml-research/ml-stable-diffusion)
- activation-checkpoint-primitive — When differentiating long rollouts end to end (BPTT, differentiable sim), segment checkpoints make memory scale less with horizon length. (repos: 1, evidence: HIPS/autograd)
- activation-compression — Compression candidates when memory and communication are the bottleneck. (repos: 1, evidence: ref/openai)
- chunk-based-heterogeneous-placement — In single-GPU training with tight GPU memory, evict by 'next use time' (Belady approximation) to minimize offload cost. (repos: 1, evidence: hpcaitech/ColossalAI)
- dora-detached-norm-cache — Treat the norm as a constant in magnitude/direction-decomposed adapters to cut backward cost and memory (DoRA paper sec. 4.3) (repos: 1, evidence: huggingface/peft)
- expandable-segments-allocator — Narrows the allocated vs reserved memory gap in online RL that alternates generation and training (repos: 1, evidence: huggingface/trl)
- expert-specialized-finetuning — When fine-tuning large MoE policies/models, train only relevant experts; converting to buffers guarantees no optimizer state, more reliably than requires_grad=False. (repos: 1, evidence: deepseek-ai/ESFT)
- fp8-activation-storage-only — Shrink PP stages by combining recomputation (LayerNorm, SwiGLU, MLA up-proj) + FP8 storage + offload. (repos: 1, evidence: ref/moonshot)
- fx-subgraph-sequential-calibration — Automate layer-wise streaming calibration and distillation by graph tracing without knowing the model structure (repos: 1, evidence: vllm-project/llm-compressor)
- ghost-norm-per-example-clipping — Training needing per-example gradient norms (DP, example weighting) without Bx memory (repos: 1, evidence: google/paxml)
- inplace-broadcast-update — Write Julia sim-step state updates with .= to avoid GC. (repos: 1, evidence: sandialabs/UnsteadyKineticRotorDynamics.jl)
- layerwise-weight-offload-hook — Running eval/reward model inference with models that do not fit in GPU (unsuitable for training loop hot paths) (repos: 1, evidence: huggingface/accelerate)
- lisa-random-layer-activation — To approximate full-parameter fine-tuning at LoRA-level memory (repos: 1, evidence: modelscope/ms-swift)
- lowbit-int32-bitpack — Storage format for low-bit checkpoints/policy weights. But pack in one shot like (W.view(-1,n_pack) << shifts).sum(-1) (repos: 1, evidence: intel/neural-compressor)
- merge-adapter-for-inference — Run the merged model when using a trained policy for deployment/eval rollouts (repos: 1, evidence: huggingface/peft)
- min-cut-fusion-boundary-remat — Choose saved activations between forward and backward by 'minimum bytes' and recompute cheap elementwise ops inside the backward fusion (repos: 1, evidence: Lightning-AI/lightning-thunder)
- paged-optimizer-unified-memory — Absorb occasional OOM spikes in long-sequence batches by evicting optimizer state (repos: 1, evidence: bitsandbytes-foundation/bitsandbytes)
- persistent-transient-allocation — Allocate work buffers that are repeatedly allocated every training step once and reuse them (repos: 1, evidence: spcl/dace)
- readonly-model-view-for-offload — Keep host copies of accelerator-resident weights as read-only mmap to reduce committed memory (repos: 1, evidence: google-ai-edge/LiteRT)
- remat-policy — Control activation memory of long BPTT/differentiable sim rollouts with a one-line policy to grow the batch. (repos: 1, evidence: jax-ml/jax)
- remat-policy-autosearch — At the memory limit, search remat/host-offload combinations via compiled memory instead of hand-picking. (repos: 1, evidence: AI-Hypercomputer/maxtext)
- selective-log-softmax-loop — Avoid materializing the full [B,T,V] log_softmax tensor when computing policy log-probs (repos: 1, evidence: huggingface/trl)
- stateless-philox-rng-recompute — Generate dropout, noise injection, and domain-randomization RNG in the training loop from (seed, step) counters so they are regenerated instead … (repos: 1, evidence: Lightning-AI/lightning-thunder)

### quantization (41)
- hadamard-rotation-incoherence — Remove outlier effects via incoherence processing before deploying low-bit policies (repos: 6, evidence: Cornell-RelaxML/quip-sharp)
- lop3-magic-number-dequant — In low-bit-weight rollout policy inference or QLoRA forward, cut dequant to 2-3 instructions without integer-conversion instructions (repos: 4, evidence: IST-DASLab/marlin)
- hessian-obs-error-compensation — The second-order error correction framework is the same for vector quantization (repos: 3, evidence: Cornell-RelaxML/quip-sharp)
- zero-point-folding-into-bias — In int8 policy inference, decompose (x - zx)*W into x*W - zx*sum(W) and precompute the sum (repos: 3, evidence: mit-han-lab/llm-awq)
- int8-dot-instructions — INT8 policy inference dot products on edge ARM (repos: 3, evidence: ARM-software/acle)
- awq-activation-aware-scale-search — When deploying a policy at low bit width, use activation-aware scales calibrated on the rollout observation distribution (minutes, no backprop) (repos: 2, evidence: mit-han-lab/llm-awq)
- calibration-absmax-hooks — Reference implementation of tensor/channel-wise scale calibration in FP8 training and QAT, but remove the asserts and go async inside a … (repos: 2, evidence: mit-han-lab/smoothquant)
- quantization-aware-training-fake-quant — A QAT schedule that converges first with floating-point training and then turns quantization on (repos: 2, evidence: pytorch/ao)
- smoothquant-outlier-migration — Before INT8 inference of policy and value networks, collect per-channel max|X| with calibration rollouts and fold it into the preceding … (repos: 2, evidence: mit-han-lab/smoothquant)
- weight-palettization-lut — Palettize deployed policy weights to speed up memory-bandwidth-bound layers (repos: 2, evidence: apple-aiml-research/ml-stable-diffusion)
- fixed-point-requantization — When exporting policies for integer-only hardware (MCU/NPU), convert float scales to Q31 integer multiplier + shift (repos: 2, evidence: ARM-software/CMSIS-NN)
- additive-codebook-quantization — When extreme low-bit compression is needed, choose codes with multi-codebook vector quantization instead of scalar and an activation-weighted objective (XᵀX) (repos: 1, evidence: Vahe1994/AQLM)
- calibration-range-method-choice — Draw int8 policy deployment calibration data from real rollout observations and compare accuracy across range estimators (repos: 1, evidence: DEEPX-AI/dx-compiler)
- lattice-vector-codebook — For extreme low-bit (2-bit) compression, high-dimensional lattice vector quantization has lower error than scalar quantization at the same bits (repos: 1, evidence: Cornell-RelaxML/quip-sharp)
- lossless-fp4-to-fp8-requant — Convert FP4 forward tensors to FP8 for backward GEMMs without restoring to BF16. (repos: 1, evidence: deepseek-ai/TileKernels)
- native-int8-train-serve — Without post-quantization loss. (repos: 1, evidence: ref/characterai)
- partial-high-precision-layers — When quantizing a policy, make the fraction of sensitive layers left at high precision a hyperparameter (repos: 1, evidence: qualcomm/ai-hub-models)
- per-warp-quant-granularity — Match the block-scale size to the thread-data mapping so scale loads finish without a shared-memory round trip (repos: 1, evidence: thu-ml/SageAttention)
- post-quant-finetune-continuous-params — For low-bit policies, freeze discrete codes and refit only a few continuous parameters with a distillation loss (repos: 1, evidence: Cornell-RelaxML/quip-sharp)
- progressive-two-level-quant — To feed low-bit weights straight into integer tensor cores, design the quantization so the restored result stays within the INT8 … (repos: 1, evidence: mit-han-lab/omniserve)
- sensitivity-mixed-bit-recipe — Automatically choose quantization bits for policy/value nets by per-layer sensitivity (action/value differences on the same inputs) (repos: 1, evidence: apple-aiml-research/ml-stable-diffusion)
- straight-through-pv-tuning — A framework that alternates continuous and discrete optimization when putting discrete variables (quantization codes, discrete structure) into training (repos: 1, evidence: Vahe1994/AQLM)
- swar-register-level-dequant — Process several small integers simultaneously in one register to cut integer conversion and multiply instructions to 1/4 (repos: 1, evidence: mit-han-lab/omniserve)
- accuracy-driven-int8-quantization — When shrinking policy inference for submission and edge deployment to INT8, search automatically with an accuracy (win-rate) floor. (repos: 1, evidence: onnx/models)
- activation-int8-dot — When rolling out quantized policies on CPU/edge, convert activations to int8 too and compute with integer dot products instead of … (repos: 1, evidence: ggml-org/llama.cpp)
- computed-codebook-decode — For kernels with many table lookups (codebooks, interpolation tables), check whether the table can be replaced by a formula - … (repos: 1, evidence: turboderp-org/exllamav3)
- double-quant-absmax — Cuts per-parameter scale overhead from 0.5 bits to about 0.127 bits at block size 64 (estimate - QLoRA paper figure) (repos: 1, evidence: bitsandbytes-foundation/bitsandbytes)
- hqq-zero-point-shrinkage — Data-free zero-point optimization to immediately low-bit a trained policy without calibration rollouts (repos: 1, evidence: huggingface/optimum-quanto)
- int4-nibble-shift-unpack — For 4-bit quantized policy/LLM inference on CPU, feed nibbles directly into dot products without sign-extension instructions (repos: 1, evidence: ARM-software/kleidiai)
- int8-block-quantized-spmv — Store preconditioners and surrogate operators where approximation suffices as int8 + row scales to reduce the memory-bandwidth bottleneck (repos: 1, evidence: su2code/SU2)
- layerwise-error-hybrid-quant — When quantizing a policy, pick layers to keep in high precision from a per-layer cumulative/single cosine error table (repos: 1, evidence: airockchip/rknn-toolkit2)
- learned-rounding-hard-sigmoid — When lowering a trained policy network to low bits, train only the rounding direction briefly with a per-layer output-reconstruction loss (repos: 1, evidence: Xilinx/brevitas)
- nf4-blockwise-quant — Keep frozen base weights in 4-bit and train only LoRA (QLoRA) to fit 7B-70B on a single GPU (repos: 1, evidence: bitsandbytes-foundation/bitsandbytes)
- per-op-quant-recipe — Per-layer-type recipe; lower bits for large tables like embedding/output layers, higher bits for sensitive layers (repos: 1, evidence: google-ai-edge/litert-torch)
- pow2-hw-aligned-fp8-scale — In FP8 training/inference, power-of-two scales make dequantization an exponent add, bit-exact reproducible with less rounding error accumulation (same idea as … (repos: 1, evidence: intel/neural-compressor)
- quantize-during-pack — Combine quantization and reordering into a single memory pass, halving preprocessing cost (repos: 1, evidence: ARM-software/kleidiai)
- runtime-stats-to-parameter-scale — A technique to prevent initial divergence by setting the initial scale from data at QAT start, together with a learned … (repos: 1, evidence: Xilinx/brevitas)
- sensitivity-weighted-kmeans-palettization — Weighted k-means that preserves important weights by squared action-loss gradients when compressing policies (repos: 1, evidence: apple/coremltools)
- shift-free-lowbit-dequant-dot — In low-bit policy inference (decode-style GEMV), push dequantization into two scalar operations outside the dot product to reach the bandwidth … (repos: 1, evidence: ml-explore/mlx)
- vnni-dot-product — Core dot product when running INT8-quantized policy inference on CPU (repos: 1, evidence: intel/optimization-manual)
- weight-only-dequant-on-load — When fitting large policy and world models on memory-tight devices, keep only the weights low-bit and check correctness bit-for-bit against … (repos: 1, evidence: modular/modular)

### low-precision-training (21)
- bf16-autocast-no-scaler — Default precision setup. (repos: 4, evidence: karpathy/nanoGPT)
- fp8-delayed-scaling — Run MLP/QKV GEMMs in FP8 on H100-class GPUs. e4m3 forward, e5m2 for backward gradients. (repos: 3, evidence: KellerJordan/modded-nanogpt)
- fp8-fine-grained-block-scaling — MoE expert GEMMs on FP8 tensor cores on Hopper+ — DeepSeek V3-style fine-grained scaling (repos: 3, evidence: deepseek-ai/DeepGEMM)
- mxfp8-block-scaled-training — Block-scaled FP8 training more robust to outliers than per-tensor scaling on Blackwell-class hardware (repos: 3, evidence: ref/nvidia)
- stochastic-rounding — Prevents small updates from vanishing through rounding in low-precision gradient and optimizer-state updates (repos: 3, evidence: karpathy/llm.c)
- fp32-master-weights — BF16 model + long gradient accumulation without precision loss; communicate only on the last accumulation step. (repos: 2, evidence: karpathy/llm.c)
- fp8-promote-accumulate-fp32 — Fix insufficient accumulation precision in low-precision matmul by accumulating short spans then moving to high-precision registers (repos: 2, evidence: deepseek-ai/DeepGEMM)
- nvfp4-two-level-block-scaling — In FP4 training and RL post-training, keep forward/backward weights consistent with 2D block scales on weights (repos: 2, evidence: nunchux-ai/nunchaku)
- bf16-autocast-inference — Wrap surrogate inference (called during rollouts) in bf16 autocast to raise GPU throughput. (repos: 1, evidence: NVIDIA/physicsnemo-cfd)
- fp8-activation-cache-bf16-moments — A reference table of where to lower precision and where to leave it when adopting FP8. (repos: 1, evidence: ref/deepseek)
- fp8-dynamic-scaling-granularity — If accuracy problems appear, raise the granularity in the order per-tensor -> per-row -> high-precision weight gradient (repos: 1, evidence: pytorch/ao)
- grad-scaler-skip-detect-no-sync — In fp16 training, keep inf-skipped updates out of schedules (repos: 1, evidence: Denys88/rl_games)
- low-precision-then-heal — A per-stage precision schedule - run the early and middle policy-training phases in low precision for speed and switch to … (repos: 1, evidence: mlcommons/training_results_v6.0)
- nvfp4-pretraining-recipe — Combination of layer selection, Hadamard and SR in Blackwell FP4 training. (repos: 1, evidence: ref/nvidia)
- same-autocast-rollout-update — In mixed-precision PPO, always match the precision used for old logprobs with that for new logprobs (repos: 1, evidence: Denys88/rl_games)
- value-hash-stochastic-rounding — Stochastic rounding for low-precision weight/optimizer updates without RNG state memory. (repos: 1, evidence: deepseek-ai/TileKernels)
- fp8-rollout-bf16-train — Raise rollout throughput. (repos: 1, evidence: ref/zhipu)
- int8-matmul-training-aqt — Use int8 MXU 2x throughput (v5e/v6e) for training (repos: 1, evidence: google/praxis)
- intranode-ep-fp8-finegrained-recompute — Confine EP within NVLink to limit all-to-all cost. (repos: 1, evidence: ref/baidu)
- low-precision-training — Train surrogate models in mixed precision (repos: 1, evidence: NVIDIA/physicsnemo)
- z-loss-logit-regularization — In bf16 training, reduce softmax-logit blow-up and loss spikes to allow a higher lr. (repos: 1, evidence: mlfoundations/open_lm)

### tensor-cores (8)
- tensor-core-mma-fragments — Control fragment layout directly (vs WMMA) to enable register reuse and double buffering (repos: 5, evidence: Bruce-Lee-LY/cuda_hgemm)
- matrix-extension-outer-product — For Arm CPU inference, fp32 -> bf16 MMLA when accuracy allows (repos: 4, evidence: ARM-software/ComputeLibrary)
- symmetric-gram-half-compute — When symmetric products are the hot path (Gram matrices, covariance, Shampoo/SOAP preconditioners), compute only half. (repos: 3, evidence: KellerJordan/modded-nanogpt)
- fused-dequant-mma-gemm — In quantized-base forward passes, unpack only per tile instead of materializing full bf16 weights, cutting bandwidth to 1/4 (repos: 3, evidence: bitsandbytes-foundation/bitsandbytes)
- amx-tile-gemm — INT8/BF16 policy inference/training GEMMs on the tile engine on Sapphire Rapids and later CPUs (repos: 2, evidence: kvcache-ai/ktransformers)
- fp8-v-transpose-in-smem — Trick for meeting operand-major requirements in FP8 training kernels via smem transpose (repos: 1, evidence: Dao-AILab/flash-attention)
- accumulator-as-next-mma-operand — When writing a 2-layer MLP (Linear -> activation -> Linear) as one kernel, feed the first GEMM result from registers … (repos: 1, evidence: modular/modular)
- w4a4-int4-tensorcore-gemm — Run the GEMMs of large-batch inference (bulk rollout evaluation) on Ampere/Ada with 4-bit integer tensor cores (repos: 1, evidence: spcl/QuaRot)

### jit-compilation (7)
- torch-compile-fullgraph — Wrap fixed-shape training steps in fullgraph so graph breaks surface as errors. (repos: 3, evidence: KellerJordan/modded-nanogpt)
- compile-step-not-loop — In curriculum training that grows horizon/rollout length, compiling only the differentiable sim step keeps shapes fixed and fuses hundreds of … (repos: 1, evidence: clementdumeril/WingJEPA)
- ptx-once-driver-jit-regcap — Run register-cap/occupancy sweeps quickly without NVRTC recompiling for each value. (repos: 1, evidence: gyuLee21/2026_AI_Pilot_Challenge-1st_Solution)
- auto-compile-reduce-overhead — For expression forwards made of chains of small elementwise ops, remove launch cost via compilation and CUDA graphs. (repos: 1, evidence: astroautomata/SymTorch)
- compiled-objective-reactant — Compile loss + gradient as one program on the same principle as jax.jit, with data resident on the device. (repos: 1, evidence: SciML/Optimization.jl)
- jit-dummy-warmup — Before benchmarking, real-time control or initial rollouts of a JIT-based simulator, call once with real types to isolate the compile … (repos: 1, evidence: flight-test-engineering/PSim-RCAM)
- xla-jit-default-on-gpu — Small MLP training steps are dominated by kernel launch overhead, so default to whole-step jit. (repos: 1, evidence: lululxvi/deepxde)

### precision (6)
- amp-dtype-per-device — Decide the mixed-precision dtype per device in one place so the same config runs on every device. (repos: 2, evidence: PINNeAPPle-Labs/PINNeAPPle)
- exp2-softmax-decomposition — In custom kernels write softmax as exp2 + reciprocal multiply (instead of division) and prevent FP16 overflow with max subtraction (repos: 1, evidence: apple-aiml-research/ml-stable-diffusion)
- fp32-grad-reduce — Prevent bf16 accumulation error in large-scale DP. (repos: 1, evidence: ref/meta)
- fp32-lm-head-rl-precision — The first thing to check when RL reward does not rise. (repos: 1, evidence: ref/minimax)
- matmul-precision-scoped — For second-order optimizers and covariance computation, use fp32 highest only for precision-sensitive parts and tensor-core precision for the rest. (repos: 1, evidence: NVIDIA-NeMo/Emerging-Optimizers)
- tf32-cudnn-autotune — Enable TF32 and cuDNN autotuning for PPO policy/value net training. (repos: 1, evidence: google-deepmind/mujoco_playground)

### sparsity (6)
- semi-structured-2-4-sparsity — For inference policy nets targeting sparse tensor core acceleration, pick 2:4 masks by OBS score (repos: 2, evidence: pytorch/ao)
- live-block-skip — Skip padded grids or inactive environment slots with per-block active flags. (repos: 1, evidence: CNCKitchen/smartInfillGenerator)
- softmax-sparsity-grad-filter — Skip useless block ops in large-vocab softmax gradients where most probabilities are near 0 (repos: 1, evidence: apple-aiml-research/ml-cross-entropy)
- nm-sparse-softmax-boolean-topk — A branch-free selection network usable as is in kernels needing a small-group top-k mask without sorting (sparse attention, MoE routing … (repos: 1, evidence: NVIDIA/Model-Optimizer)
- skip-softmax-tile-skipping — In long-context policy/world-model inference, skip KV tiles with negligible contribution without retraining, cutting memory bandwidth and compute together (repos: 1, evidence: NVIDIA/Model-Optimizer)
- sparsity-aware-training-hook — If the deployment NPU supports sparse acceleration, learn the sparsity pattern during training (repos: 1, evidence: airockchip/rknn-toolkit2)

### autotuning (3)
- per-arch-measured-tile-table — Keep kernel configs in measured per-generation tables and select by compute capability at runtime (repos: 3, evidence: unslothai/unsloth)
- wave-quantization-tile-select — Use this formula first to check whether a hand-picked GEMM tile leaves the last wave empty for the SM count (repos: 3, evidence: stas00/ml-engineering)
- measured-plan-search — At training start, actually time kernel candidates (block size, decomposition) and cache results per machine in a file (repos: 1, evidence: FFTW/fftw3)

### memory-layout (3)
- offline-weight-repack — Export deployed policy weights in the target kernel's read order (repos: 10, evidence: IST-DASLab/marlin)
- offline-memory-plan — Plan the intermediate buffers of the step loop at compile time to remove per-step allocation and make CUDA Graph recording … (repos: 2, evidence: mlc-ai/mlc-llm)
- typed-parameter-buffers — In system identification and parameter optimization, keep only the parameters to differentiate as a contiguous vector to cut gradient computation … (repos: 1, evidence: SciML/ModelingToolkit.jl)

### algo-selection (2)
- batch-size-kernel-switch — Use the same low-bit weights through different kernel paths for rollout (small batch) and training update (large batch) (repos: 1, evidence: Vahe1994/AQLM)
- cpu-for-small-mlp-policy — If the policy is small and the env is on CPU, keep the device on CPU, or conversely move the … (repos: 1, evidence: DLR-RM/stable-baselines3)

### async-pipelining (2)
- multistage-async-copy-pipeline — Overlap loading the next K tile with compute in large-batch policy GEMMs and observation encoders (repos: 14, evidence: Bruce-Lee-LY/cuda_hgemm)
- l2-bulk-prefetch — Load small weights the next kernel will read (e.g., a draft model) into L2 while the previous kernel runs (sm90+) (repos: 1, evidence: sgl-project/sglang)

### kernel-fusion (2)
- kernel-fusion — Merge iterative solver inner stages to remove global memory round trips (repos: 1, evidence: google-deepmind/mujoco_warp)
- fused-parallel-projection — Fuse multiple Linears reading the same features (e.g. policy and value heads) into a single GEMM (repos: 1, evidence: google-ai-edge/litert-torch)

### launch-sync (2)
- cuda-graph-capture — When kernels are many and short, like small policy-net rollout inference, replay a graph through one class wrapper (repos: 27, evidence: Cornell-RelaxML/quip-sharp)
- cuda-graph-scope-selection — Wrap training steps such as PPO updates in a graph if shapes are static to remove host launch overhead, but … (repos: 1, evidence: NVIDIA/skills)

### optimizer-design (2)
- newton-schulz-orthogonalized-update — Apply to transformer/CNN hidden weight updates to reach the same loss in fewer steps. 3 matmuls × 5 iterations only … (repos: 6, evidence: KellerJordan/Muon)
- decoupled-weight-decay-matrix-optimizer — Prevents weight/activation RMS from growing beyond the bf16 range in long training (one of the README's 'two keys to scaling … (repos: 1, evidence: MoonshotAI/Moonlight)

### cache-blocking (1)
- l2-tile-rasterization-swizzle — Group large-GEMM block launch order into strips so concurrently running blocks share the same A rows (repos: 12, evidence: Bruce-Lee-LY/cuda_hgemm)

### codegen (1)
- runtime-jit-asm-kernel — Use shape-fixed specialized kernels for small block matrices (per-joint 6x6, element stiffness matrices, small MLP layers) (repos: 3, evidence: libxsmm/libxsmm)

### diagnose (1)
- launch-delay-stats — If small MLP policy/env step kernels take a few us, confirm launch-boundness with these stats (repos: 1, evidence: facebookresearch/HolisticTraceAnalysis)

### kernel-structure (1)
- scan-unroll — For sim substep scans with short bodies, raise unroll to 2–8 to change loop overhead/fusion opportunities, then measure. (repos: 1, evidence: jax-ml/jax)

### measurement (1)
- achievable-peak-measurement — MFU = measured FLOP/s divided by MSMF is needed to see the remaining headroom correctly (repos: 1, evidence: stas00/ml-engineering)

### registers-occupancy (1)
- compile-time-dims — Remove per-entity-type branches via template specialization so inner loops are constant-folded (repos: 11, evidence: DLR-AMR/t8code)

### vectorization (1)
- analytic-gradient-vectorized — Compute gradients of auxiliary policy terms (uncertainty avoidance etc.) in closed form in batch instead of autodiff to meet real-time … (repos: 1, evidence: DLR-RM/CAPOF)

### verification (1)
- bitwise-deterministic-rl — Compare training curves before and after optimization bit by bit to judge whether the result changed (repos: 1, evidence: THUDM/slime)
