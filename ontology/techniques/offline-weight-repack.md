# Pack RHS (weights) once into nr x kr blocks with column sums, scales, bias attached (rhs packing kernel) (`offline-weight-repack`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `instruction-throughput`, `latency-bound`, `memory-bandwidth`, `memory-roundtrip`, `preprocessing-cost`, `uncoalesced-access`
- Repositories: 10

Also known as: Copy of Marlin kernel plus GPTQ→Marlin repack kernel run on GPU / Do weight rearrangement and Winograd transform only once before inference (create_pipeline) / Pack the RHS (weights) once into nr x kr blocks with column sums, scales and bias attached (rhs packing kernel); the kernel handles zero-point correction via column sums / Pack weights and biases once at operator creation in microkernel nr x kr order (packing.cc); inference uses only packed buffers / PackBMatrix - pre-pack weights into the kernel block layout and compute the column offsets (sums for zero-point correction) together / PrepackedCache keeps packing results for the same matrix (RNN weights etc.) in an LRU to skip packing in repeated GEMV / Repack 4-8 blocks interleaved (block_q4_0x4/x8) for CPU so one SIMD register holds nibbles from multiple rows / Reshuffle quantized weights and scales offline into tensor core fragment order / Store weights pre-rearranged in kernel-fragment and tensor-core register order / The float MVE path reorders constant weights offline into NTxN blocks to eliminate gather access

## Cases

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- Evidence: [README.md · Experimental Float API (arm_nn_weight_format_flt)](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/README.md)
- Use in training: Export deployed policy weights in the target kernel's read order

```
MVE performance is generally better when constant weights are provided in the
packed NTxN layout instead of the standard NT x T layout. This avoids the
gather-heavy RHS access pattern
```

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- Evidence: [kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0.c · kai_run_rhs_pack_nxk_qsi4cxp_qs4cxs1s0](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0.c), [kai/ukernels/matmul/pack/README.md · Packing format description](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/pack/README.md)
- Use in training: Pack once on policy weight sync

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- Evidence: [marlin/__init__.py · _get_perms / Layer.pack](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/__init__.py)
- Use in training: Reshuffle fixed weights (deployed policy, frozen teacher) once so each step's dequant lands directly in mma input registers
- Pitfalls: only in multiple of 128, out multiple of 256, groupsize -1 or 128 allowed (Layer.__init__)
- Pitfalls: format is kernel-specific, so moving to another kernel needs repacking

```
w = w.reshape((self.k // tile, tile, self.n // tile, tile))
w = w.permute((0, 2, 1, 3))
res = res.reshape((-1, _perm.numel()))[:, _perm].reshape(res.shape)
interleave = np.array([0, 2, 4, 6, 1, 3, 5, 7])
```

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- Evidence: [src/layer/arm/convolution_arm.cpp · Convolution_arm::create_pipeline](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/convolution_arm.cpp)
- Use in training: When deploying an inference-only policy, pre-arrange weights in microkernel order to remove per-step rearrangement cost
- Pitfalls: Transformed weights use more memory (a Winograd 6x6 tile is 4x the original 3x3) - release the original with lightmode

```
if (opt.use_winograd63_convolution && (num_input <= 128 && num_output <= 128))
    conv3x3s1_winograd63_transform_kernel(weight_data, weight_winograd63_data, num_input, num_output, opt);
...
convolution_im2col_gemm_transform_kernel(weight_data, weight_sgemm_data, ...);
```

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- Evidence: [ggml/src/ggml-cpu/repack.cpp · make_block_q4_0x4](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cpu/repack.cpp)
- Use in training: For ARM edge rollouts, repack weights at load so vmmlaq (2x8x2 int8 matmul) and vdotq consume multiple rows at once

```
// interleave 4 block_q4_0s in blocks of blck_size_interleave
// in the interleaved block_q4_0x4, place deltas for 4 block_q4_0 blocks
// first, then interleave quants from 4 block_q4_0s
```

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- Evidence: [src/reference/packing.cc · xnn_pack_f32_gemm_goi_w etc.](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/reference/packing.cc)
- Use in training: Pack the rollout policy copy once per sync and reuse for thousands of steps
- Pitfalls: Repacking cost in training where weights change every step; inference only

### [google/ruy](../../analyses/google__ruy.md)

- Evidence: [ruy/prepacked_cache.h · PrepackedCache](https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/prepacked_cache.h)
- Use in training: Do not repeat weight packing every step in recurrent policy (LSTM) rollouts
- Pitfalls: Cache must be invalidated when weights change

```
// Current use cases (RNNs with GEMV operations) indicate that ejection is rare
// and memory constraints are tight, so we devote no additional storage to the LRU mechanism
```

### [huggingface/optimum-quanto](../../analyses/huggingface__optimum-quanto.md)

- Evidence: [optimum/quanto/library/extensions/cuda/marlin/gptq_marlin_repack.cu · gptq_marlin_repack](https://github.com/huggingface/optimum-quanto/blob/d0b252b64a93df68594cf8674818df509737c77b/optimum/quanto/library/extensions/cuda/marlin/gptq_marlin_repack.cu)
- Use in training: Do repack preprocessing as a GPU kernel too to cut load time

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- Evidence: [src/PackBMatrix.cc · PackBMatrix](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/PackBMatrix.cc)
- Use in training: A fixed-weight inference path

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [csrc/quantization/marlin/gptq_marlin_repack.cu · gptq_marlin_repack](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/gptq_marlin_repack.cu), [csrc/quantization/marlin/awq_marlin_repack.cu · awq_marlin_repack](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/awq_marlin_repack.cu)
- Use in training: Rearrange inference-only weights once at load to remove per-step shuffle cost
- Pitfalls: The rearranged format is tied to the kernel tile size so changing tiles requires reconverting checkpoints

