# mit-han-lab/llm-awq — AWQ 원구현 + TinyChat

## 속도 주장
| 주장 | 장비 |
|---|---|
| W4A16 이 FP16 보다 2.7배 | RTX 4090, LLaMA-3-8B |
| 2.9배 | Jetson Orin |

## 기법
1. **활성 인지 스케일 탐색** (`awq/quantize/auto_scale.py`): s = x_max^α, α∈{0, 0.05, …, 0.95}, 정규화 s/sqrt(max·min), 블록 출력 MSE 최소. 스케일은 앞 LayerNorm/fc 에 흡수(추론 비용 0).
2. **W4A16 GEMV** (`quantization_new/gemv/gemv_cuda.cu`): kInterleave=4 행 인터리브, float4 로 int4 32개 적재, scale·scaled_zero 로 역양자화, `__shfl_xor_sync` 16·8·1 단계만 써서 같은 출력행 부분합 축약 후 공유메모리 마무리.

## 학습에 쓰는 법
- 정책 저비트 배포: 롤아웃 관측으로 보정.

## 출처
- https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py
- https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu
- https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/README.md
