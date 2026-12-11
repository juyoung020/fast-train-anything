# ARM-software/CMSIS-NN 분석

## 개요
Cortex-M 용 신경망 커널 라이브러리. int8/int16(TFLite 양자화 규격)·int4 가중치, 실험적 fp16/fp32(Helium). 함수 하나당 파일 하나, 순수 C → DSP → MVE 세 단계 구현. TFLM 참조와 비트 동일. 커밋 `f71cc00`.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 정량 수치 없음 | README.md | 지원 표만 |

## 기법
1. **영점 기여 바이어스 접기** (`arm_nn_mat_mult_nt_t_s8.c`). 가중치 행 합 × lhs_offset + bias 를 누산기 초기값으로. 내부 루프는 순수 int8 내적만.
2. **SXTB16+SMLAD** — 32비트 로드 하나(int8×4)를 짝/홀 16비트 쌍으로 펼쳐 SMLAD 2회 = MAC 4. 2x2 출력 블록, 16열 언롤.
3. **고정소수 재양자화** (`arm_nnsupportfunctions.h::arm_nn_requantize`). Q31 multiplier + shift. 단일 반올림/이중 반올림/인라인 asm 세 판. MVE 판은 `vqdmulhq_n_s32` + `vrshlq_s32`.
4. **ISA 단계별 판** — `ARM_MATH_MVEI` / `ARM_MATH_DSP` / 순수 C.
5. **float 가중치 NTxN 오프라인 재배치** — MVE에서 gather 제거.

## 검증·측정
TFLite 인터프리터로 만든 테스트 벡터와 비트 동일 대조(Tests/UnitTest).

## 학습에 쓰는 법
int8 정책을 MCU·NPU에 내보낼 때 영점 접기·Q31 재양자화를 그대로 쓰고, 정수 경로를 참조 구현과 비트 비교로 검증.

## 출처
- https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c
- https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Include/arm_nnsupportfunctions.h
- https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/README.md
