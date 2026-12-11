# thu-ml/SageAttention 분석

## 개요
INT8/FP8 양자화 어텐션(SageAttention 1/2/2++). 추론용이지만 저정밀 행렬곱의 정확도 보정(평활화, 2단 누산, 조각 단위 스케일)이 학습 커널에도 쓰인다. 읽은 커밋 `eed55af`.

## 속도 주장
| 주장 | 출처 |
|---|---|
| RTX5090 560T, FA2 의 2.7배 | README.md |
| Hopper 에서 FA3-FP8 과 같은 속도, 더 나은 정확도 | README.md |

## 기법
1. **smooth-K** (`sageattention/core.py`) — `km = k.mean(seq)` 를 빼고 INT8. softmax 행 이동 불변 → 출력 동일, LSE 만 보정.
2. **2단 누산** — FP8 PV MMA 누산기가 부정확한 sm89 는 `fp32+fp16`, sm90 은 `fp32+fp32`, sm120 은 정확해서 단순.
3. **워프/스레드 단위 스케일** — 역양자화를 레지스터에서.
4. **아키텍처별 경로** 자동 선택.

## 학습에 쓰는 법
FP8/INT8 학습 GEMM 에 결과 불변 이동(평균 빼기) 으로 범위 축소, 하드웨어 누산 정밀도 확인 후 승격.

## 출처
- https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py
- https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh
- https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/README.md
