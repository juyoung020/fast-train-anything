# 에필로그 융합 — 누산기 레지스터에서 바로 스케일·바이어스·활성화·보조 출력(EVT 비지터 트리) (`epilogue-fusion`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 7개

다른 이름: GEMM 에필로그에 SwiGLU/sReLU/Amax/양자화를 융합(FP8 다음 층 스케일용 amax 를 GEMM 안에서) / GEMM 에필로그에서 바이어스·ReLU6류 min/max 클램프를 레지스터 상태로 적용 / GEMM 출력 단계에서 relu/relu6/leaky relu 플래그로 활성 적용 / GEMM 템플릿 뒤 원소별 연산을 템플릿 store 단계에 붙여 생성 / cuBLASLt 에필로그로 bias·GELU(및 역방향 dGELU)를 GEMM에 붙임 / post-ops 속성으로 eltwise·sum·binary·스케일을 누산기 저장 직전에 적용(store_accumulators_apply_post_ops) / 에필로그 융합 — 누산기 레지스터에서 바로 스케일·바이어스·활성화·보조 출력(EVT 비지터 트리)

## 사례

### [NVIDIA/cudnn-frontend](../../analyses/NVIDIA__cudnn-frontend.md)

- 근거: [python/cudnn/gemm/cutedsl/dense/swiglu · GEMM + SwiGLU](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/python/cudnn/gemm/cutedsl/dense/swiglu), [python/cudnn/gemm/cutedsl/dense/amax · GEMM + Amax](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/python/cudnn/gemm/cutedsl/dense/amax)
- 학습에 쓰는 법: FP8 학습에서 amax 를 따로 읽는 패스를 없앤다.

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cutlass/epilogue/fusion/operations.hpp · LinCombPerRowBiasEltActAux](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/epilogue/fusion/operations.hpp), [include/cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp · FusionCallbacks](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp)
- 학습에 쓰는 법: Linear+bias+GELU 같은 연쇄를 GEMM 하나로 끝내 활성화 왕복을 없앤다
- 함정: 에필로그는 smem 을 거쳐 coalesced 로 쓰므로 smem 예산을 메인루프와 나눠 씀

```
struct LinCombPerRowBiasEltAct ...      // D = act(alpha*acc + beta*C + bias)
struct LinCombPerRowBiasEltActAux ...   // + 활성화 전 값 보조 출력(역전파용)
```

### [PaddlePaddle/Paddle-Lite](../../analyses/PaddlePaddle__Paddle-Lite.md)

- 근거: [lite/backends/arm/math/packed_sgemm.cc · sgemm_prepacked_8x12 (flag_act)](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/arm/math/packed_sgemm.cc)
- 학습에 쓰는 법: Linear+활성을 한 커널로

```
int flag_act = 0x00;  // relu: 1, relu6: 2, leakey: 3
```

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- 근거: [source/backend/cpu/arm/arm64/MNNPackedMatMul.S · MNNPackedMatMul (postParameters)](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/backend/cpu/arm/arm64/MNNPackedMatMul.S)
- 학습에 쓰는 법: 정책 MLP의 Linear+활성화를 한 커널로 — 중간 텐서를 메모리에 안 씀

```
cbz x4, Start
ld1 {v5.4s}, [x4]
dup v6.4s, v5.s[2] // Min Value
dup v7.4s, v5.s[3] // Max Value
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/matmul.cuh · matmul_cublaslt (cublasLtEpilogue_t, gelu_fusion)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/matmul.cuh)
- 학습에 쓰는 법: Linear→bias→활성은 GEMM 에필로그로 한 번에 쓰게 해 중간 텐서 왕복 제거.
- 함정: train_gpt2.cu 기본 gelu_fusion=0(주석: off for now). 켤 때 정확도·속도 재확인 필요.

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/kernel/templates/triton_mm.py.jinja · store_output](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/kernel/templates/triton_mm.py.jinja), [torch/_inductor/config.py · epilogue_fusion](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- 학습에 쓰는 법: 정책망 Linear+활성화+잔차를 한 GEMM 커널로 — max-autotune 모드에서 Triton 템플릿이 선택될 때 자동
- 함정: 에필로그 앞에서 인덱스(rm, rn)를 재계산해 누산기 루프 동안 레지스터를 비운다 — 에필로그가 길면 다시 스필 위험

```
# rematerialize rm and rn to save registers
rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(INDEX_DTYPE)
rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
mask = (idx_m < M) & (idx_n < N)
# inductor generates a suffix
{{store_output(("idx_m", "idx_n"), "acc", "mask", val_shape=("BLOCK_M", "BLOCK_N"))}}
```

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- 근거: [doc/functional_api/programming_model/attributes_post_ops.md · post-ops](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/functional_api/programming_model/attributes_post_ops.md), [src/cpu/x64/brgemm/jit_brgemm_kernel.cpp · store_accumulators_apply_post_ops](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp)
- 학습에 쓰는 법: CPU 추론 정책의 Linear+bias+ReLU 를 한 커널로
- 함정: 지원 안 되는 조합은 융합 없이(또는 참조 구현으로) 실행 — 문서가 '느리면 융합 의미 없음' 경고

```
The operation fusion typically reduces the memory bandwidth pressure hence leading to higher performance.
```

