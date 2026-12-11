# deepseek-ai/FlashMLA 분석

## 개요
DeepSeek MLA 어텐션 커널(현재 SM100/Ascend, 희소·FP8/FP4 KV). 학습보다 추론용이지만 딥다이브 문서가 "루프라인으로 병목 판정 → 스케줄 재설계" 과정을 수식과 함께 보여 줘 커널 설계 방법론 자료로 값지다. 읽은 커밋 `98cea92`.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| 660 TFlops, 텐서코어 80%(스로틀 정격 대비), 3 TB/s | docs/20250422-new-kernel-deep-dive.md | H800, 이전 커밋 |
| 융합 커널 프리필 1460 / 디코딩 950 TFlops | README.md | B200 |
| 희소 프리필 1350, 디코딩 1024 TFlops | README.md | B200 |

## 기법
1. **루프라인 판정** — FLOP/바이트 = h_q·s_q 근사, H800 스로틀 정격 865 TFlops / 3.35 TB/s → h_q·s_q ≥ 128 이면 계산형.
2. **시소 스케줄** — 출력 64×512 가 한 워프그룹 레지스터(32768개)를 넘어 좌우로 분할, KV 블록 두 개를 두 워프그룹이 교차 처리하며 스케일 보정 순서를 맞춤(온라인 softmax 와 동치). 계산형에서 5~15% 향상, 메모리형에선 약 2% 손해.
3. **세밀 TMA-GEMM** — 64×576 블록을 64×64 TMA 9개로 → 조각마다 GEMM 시작.
4. **EVICT_FIRST 캐시 힌트** — L2 적중률 개선(실험).
5. **PDL** — split-KV 커널과 combine 커널 겹침.
6. **타일 스케줄러** — 요청·블록을 SM 에 균형 배정.
7. **전·후처리 융합** — Q-norm·RoPE·어텐션·O-RoPE·FP8 캐스트 단일 커널.

## 검증·측정
`tests/test-*.py` 가 참조와 대조 후 TFlops 출력.

## 반면교사
- 계산형 최적화(시소)가 메모리형 설정에선 약간 손해 → 설정별 커널 분기 필요.

## 학습에 쓰는 법
커널 설계 전 산술 강도 계산 → 계산형이면 CUDA 코어/텐서코어 겹치기, 메모리형이면 바이트 줄이기. 작은 전·후처리는 주 커널에 융합, 연속 커널은 PDL.

## 출처
- https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md
- https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md
- https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp
