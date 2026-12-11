# ref/nvidia

- URL: https://arxiv.org/abs/2509.25149
- commit: `0`
- relevance: core

## 개요

NVIDIA 공개 문서 — NVFP4 사전학습 레시피(12B·10T 토큰), FP8/MXFP8 블로그, Megatron Core MoE 기술 보고서(2603.07685).

## 속도 주장

| 인용 | 하드웨어 | 규모 | 값 |
|---|---|---|---|
| achieves 1,233/1,048 TFLOPS/GPU for DeepSeek-V3-685B | GB300 / GB200 | DeepSeek-V3 685B | 1233 TFLOPS/GPU |

## 기법

### nvfp4-pretraining-recipe — NVFP4 사전학습 — 16원소 블록 E4M3 스케일+FP32 텐서 스케일, 가중치 16x16 2D 스케일, Wgrad 입력에만 16x16 랜덤 하다마드, 기울기 확률적 반올림, 선형층 ~16%(앞 2·뒤 8 블록) BF16, 감쇠 직전 BF16 전환

- 분류 `low-precision-training`, 병목 compute-bound, numerical-drift
- 근거: [https://arxiv.org/abs/2509.25149 · NVFP4 recipe](https://arxiv.org/abs/2509.25149)
- 효과: MMLU-Pro 62.58 vs FP8 62.62; 8.2T 토큰 후 BF16 전환으로 손실 상대오차 1.5%→0.5%; MXFP4 는 같은 손실에 토큰 36% 더 (12B, 10T 토큰)
- 함정: 고정밀 층은 15% 미만, 주로 끝쪽
- 학습에 쓰는 법: Blackwell FP4 학습 시 층 선택·하다마드·SR 조합.

### hadamard-rotation-incoherence — Wgrad GEMM 입력에만 고정 랜덤 부호 16x16 하다마드(모든 층 공유)

- 분류 `quantization`, 병목 numerical-drift
- 근거: [https://arxiv.org/html/2509.25149v2 · Random Hadamard transform](https://arxiv.org/html/2509.25149v2)
- 학습에 쓰는 법: FP4 기울기 이상치 분산.

### moe-parallel-folding — Parallel Folding — 어텐션과 MoE 층에 서로 다른 병렬 설정(예 어텐션 TP4, MoE ETP1·큰 EP)

- 분류 `parallelism-model`, 병목 communication
- 근거: [https://arxiv.org/abs/2603.07685 · Parallel Folding](https://arxiv.org/abs/2603.07685)
- 효과: EP all-to-all 비중 30-40%→5% 미만(겹치기 포함), 전문가 통신 겹침 93% (DeepSeek-V3 H100)
- 함정: DeepEP 겹치기는 GPU당 SM 20개 사용, GEMM 효율 ~20% 손해
- 학습에 쓰는 법: MoE 와 dense 부분의 최적 병렬화를 분리.

### selective-activation-recompute — 세밀 재계산 — MLA up-proj·SwiGLU·LayerNorm 만 재계산

- 분류 `memory-saving`, 병목 activation-memory
- 근거: [https://arxiv.org/html/2603.07685v2 · 4.1.4 Table 4](https://arxiv.org/html/2603.07685v2)
- 효과: GPU당 42.4 GB 절약, 계산 오버헤드 5% 미만 (DeepSeek-V3 256 GPU)
- 학습에 쓰는 법: 싼 연산만 골라 재계산.

### cuda-graph-capture — MoE 부분 CUDA 그래프 — 정적 부분만 캡처, dispatch~combine 은 밖에

- 분류 `launch-sync`, 병목 launch-overhead, host-sync
- 근거: [https://arxiv.org/html/2603.07685v2 · 4.3.6 CUDA Graphs](https://arxiv.org/html/2603.07685v2)
- 효과: GB200 DeepSeek-V3 종단 ~10%, 메모리 ~7 GB 추가 ()
- 함정: 드롭리스 MoE 동적 모양은 호스트 동기 필요 — 동기 없는 커널과 함께
- 학습에 쓰는 법: CPU 런치 병목 제거.

### mxfp8-block-scaled-training — FP8 레시피 — 지연 스케일(amax 이력) vs 현재 스케일, MXFP8 32블록 E8M0

- 분류 `low-precision-training`, 병목 compute-bound
- 근거: [https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/ · FP8 recipes](https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/)
- 효과: 대규모 MoE 에서 FP8 종단 10-25%, FP8 활성 저장으로 ~16 GB(12%) 절약 ()
- 함정: 지연 스케일은 순간 스파이크가 이력을 오염
- 학습에 쓰는 법: Hopper는 텐서 스케일, Blackwell은 MXFP8.

## 반면교사

- 최적화 안 된 all-to-all 이 DeepSeek-V3형 학습 시간의 최대 60% (https://arxiv.org/abs/2603.07685)

## 메모

- Nemotron 보고서·NeMo-RL 문서는 다른 기록(NVIDIA-NeMo__RL) 참조.
