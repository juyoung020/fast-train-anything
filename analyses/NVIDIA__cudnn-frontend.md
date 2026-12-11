# NVIDIA/cudnn-frontend

- URL: https://github.com/NVIDIA/cudnn-frontend
- commit: `d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3`
- relevance: core

## 개요

cuDNN 그래프 API 프런트엔드 + 오픈소스 CuTe DSL 커널(GEMM+SwiGLU/Amax 융합, MoE grouped GEMM+GLU/양자화/wgrad, SDPA fp8/mxfp8, 블록 스케일 양자화 MXFP8·NVFP4). 실행 계획에서 CUDA 그래프를 직접 만드는 API, 결정적 역전파 모드 포함.

## 기법

### epilogue-fusion — GEMM 에필로그에 SwiGLU/sReLU/Amax/양자화를 융합(FP8 다음 층 스케일용 amax 를 GEMM 안에서)

- 분류 `kernel-fusion`, 병목 memory-roundtrip, memory-bandwidth
- 근거: [python/cudnn/gemm/cutedsl/dense/swiglu · GEMM + SwiGLU](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/python/cudnn/gemm/cutedsl/dense/swiglu)
- 근거: [python/cudnn/gemm/cutedsl/dense/amax · GEMM + Amax](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/python/cudnn/gemm/cutedsl/dense/amax)
- 학습에 쓰는 법: FP8 학습에서 amax 를 따로 읽는 패스를 없앤다.

### mxfp8-block-scaled-training — 블록 스케일 양자화 — MXFP8 은 32개마다 E8M0 스케일, NVFP4 는 16개마다 E4M3 스케일 + FP32 전역 스케일; scale=round_up(amax/vmax)

- 분류 `low-precision-training`, 병목 compute-bound, memory-bandwidth
- 근거: [docs/operations/BlockScaling.md · block_scale_quantize](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/docs/operations/BlockScaling.md)

```
scale = quantize_round_up(amax(vals) / vmax_otype)
output = quantize_round_to_even(vals / scale)
```
- 함정: 블록 스케일 텐서와 그 전치는 수치가 달라 둘 다 고정밀에서 다시 양자화해야 한다
- 학습에 쓰는 법: Blackwell 에서 FP8/FP4 학습 GEMM 입력 준비.

### cuda-graph-capture — 실행 계획에서 CUDA 그래프를 직접 생성하고 포인터만 update_cuda_graph 로 바꿔 재사용

- 분류 `launch-sync`, 병목 launch-overhead
- 근거: [docs/developer/misc.mdx · Native CUDA Graph API (populate_cuda_graph / update_cuda_graph)](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/docs/developer/misc.mdx)
- 효과: user object 가 붙은 그래프는 작은 그래프에서 재생당 약 1-2 us 추가 (H100, CUDA 13)
- 함정: CUDNN_CUDA_GRAPH_RETENTION=none 이면 계획 수명을 앱이 관리해야 — 아니면 낡은 코드 재생
- 학습에 쓰는 법: 주소만 바뀌는 반복 스텝을 재캡처 없이 그래프로.

## 검증

- bit-determinism: test/python/determinism_goldens — 결정적 역전파 결과를 골든 파일과 비트 대조

## 측정 방법

- benchmark/attention_training: 반복 20회, 앞 5회 버린 중앙값, deterministic_bwd 켜고 끈 오버헤드 차트 별도

