# 연산자 생성 시 가중치·바이어스를 마이크로커널 nr×kr 순서로 한 번 패킹(packing.cc), 추론 때는 패킹된 버퍼만 사용 (`offline-weight-repack`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `instruction-throughput`, `latency-bound`, `memory-bandwidth`, `memory-roundtrip`, `preprocessing-cost`, `uncoalesced-access`
- 사용 저장소: 10개

다른 이름: CPU 용 블록 4~8개를 인터리브(block_q4_0x4/x8)로 재배치해 SIMD 레지스터 하나에 여러 행의 니블을 담음 / Marlin 커널 사본과 GPTQ→Marlin 재배열(repack) 커널을 GPU 에서 수행 / PackBMatrix — 가중치를 커널 블록 배치로 미리 패킹하고 열 오프셋(zero-point 보정용 합) 을 같이 계산 / PrepackedCache — 같은 행렬(RNN 가중치 등) 의 패킹 결과를 LRU 로 보관해 반복 GEMV 에서 패킹 생략 / RHS(가중치) 를 nr×kr 블록 + 열 합(sum)·스케일·바이어스를 붙인 형식으로 한 번 패킹(rhs 패킹 커널), 커널은 zero-point 보정을 열 합으로 처리 / float MVE 경로는 상수 가중치를 NTxN 묶음 배치로 오프라인 재배치해 gather 접근 제거 / 가중치 재배치·Winograd 변환을 추론 전(create_pipeline) 한 번만 / 가중치를 커널 fragment·텐서코어 레지스터 순서로 미리 재배치해 저장 / 양자화 가중치·스케일을 텐서코어 조각(fragment) 순서로 오프라인 재배열 / 연산자 생성 시 가중치·바이어스를 마이크로커널 nr×kr 순서로 한 번 패킹(packing.cc), 추론 때는 패킹된 버퍼만 사용

## 사례

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- 근거: [README.md · Experimental Float API (arm_nn_weight_format_flt)](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/README.md)
- 학습에 쓰는 법: 배포 정책 가중치를 대상 커널의 읽기 순서로 내보낸다

```
MVE performance is generally better when constant weights are provided in the
packed NTxN layout instead of the standard NT x T layout. This avoids the
gather-heavy RHS access pattern
```

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- 근거: [kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0.c · kai_run_rhs_pack_nxk_qsi4cxp_qs4cxs1s0](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0.c), [kai/ukernels/matmul/pack/README.md · 패킹 형식 설명](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/pack/README.md)
- 학습에 쓰는 법: 정책 가중치 동기화 때 한 번 패킹

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- 근거: [marlin/__init__.py · _get_perms / Layer.pack](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/__init__.py)
- 학습에 쓰는 법: 고정 가중치(배포 정책·고정 교사 모델)는 한 번 재배열해 두고 매 스텝 역양자화가 곧바로 mma 입력 레지스터가 되게 한다
- 함정: in 128의 배수, out 256의 배수, groupsize -1 또는 128만 허용(Layer.__init__)
- 함정: 형식이 커널 전용이라 다른 커널로 옮길 때 재패킹 필요

```
w = w.reshape((self.k // tile, tile, self.n // tile, tile))
w = w.permute((0, 2, 1, 3))
res = res.reshape((-1, _perm.numel()))[:, _perm].reshape(res.shape)
interleave = np.array([0, 2, 4, 6, 1, 3, 5, 7])
```

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- 근거: [src/layer/arm/convolution_arm.cpp · Convolution_arm::create_pipeline](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/convolution_arm.cpp)
- 학습에 쓰는 법: 추론 전용 정책 배포 시 가중치를 마이크로커널 순서로 미리 배치해 매 스텝 재배치 비용 제거
- 함정: 변환된 가중치는 메모리를 더 씀(Winograd 6x6 타일은 원본 3x3의 4배) — lightmode로 원본 해제

```
if (opt.use_winograd63_convolution && (num_input <= 128 && num_output <= 128))
    conv3x3s1_winograd63_transform_kernel(weight_data, weight_winograd63_data, num_input, num_output, opt);
...
convolution_im2col_gemm_transform_kernel(weight_data, weight_sgemm_data, ...);
```

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- 근거: [ggml/src/ggml-cpu/repack.cpp · make_block_q4_0x4](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cpu/repack.cpp)
- 학습에 쓰는 법: ARM 엣지 롤아웃에서 vmmlaq(2x8x2 int8 행렬곱)·vdotq 가 여러 행을 한 번에 먹도록 가중치를 로드 시 재배치

```
// interleave 4 block_q4_0s in blocks of blck_size_interleave
// in the interleaved block_q4_0x4, place deltas for 4 block_q4_0 blocks
// first, then interleave quants from 4 block_q4_0s
```

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- 근거: [src/reference/packing.cc · xnn_pack_f32_gemm_goi_w 등](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/reference/packing.cc)
- 학습에 쓰는 법: 롤아웃용 정책 사본은 동기화 때 한 번 패킹하고 수천 스텝 재사용
- 함정: 가중치가 매 스텝 바뀌는 학습에는 재패킹 비용 — 추론 전용

### [google/ruy](../../analyses/google__ruy.md)

- 근거: [ruy/prepacked_cache.h · PrepackedCache](https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/prepacked_cache.h)
- 학습에 쓰는 법: 순환 정책(LSTM) 롤아웃에서 가중치 패킹을 스텝마다 반복하지 않음
- 함정: 가중치가 바뀌면 캐시 무효화 필요

```
// Current use cases (RNNs with GEMV operations) indicate that ejection is rare
// and memory constraints are tight, so we devote no additional storage to the LRU mechanism
```

### [huggingface/optimum-quanto](../../analyses/huggingface__optimum-quanto.md)

- 근거: [optimum/quanto/library/extensions/cuda/marlin/gptq_marlin_repack.cu · gptq_marlin_repack](https://github.com/huggingface/optimum-quanto/blob/d0b252b64a93df68594cf8674818df509737c77b/optimum/quanto/library/extensions/cuda/marlin/gptq_marlin_repack.cu)
- 학습에 쓰는 법: 재배열 전처리 자체도 GPU 커널로 해 로딩 시간을 줄인다

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- 근거: [src/PackBMatrix.cc · PackBMatrix](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/PackBMatrix.cc)
- 학습에 쓰는 법: 고정 가중치 추론 경로

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [csrc/quantization/marlin/gptq_marlin_repack.cu · gptq_marlin_repack](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/gptq_marlin_repack.cu), [csrc/quantization/marlin/awq_marlin_repack.cu · awq_marlin_repack](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/awq_marlin_repack.cu)
- 학습에 쓰는 법: 추론 전용 가중치는 로드 시 한 번 재배치해 매 스텝 셔플 비용을 없앤다
- 함정: 재배치 형식이 커널 타일 크기에 묶여서 타일을 바꾸면 체크포인트를 다시 변환해야 한다

