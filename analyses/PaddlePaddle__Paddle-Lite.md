# PaddlePaddle/Paddle-Lite 분석

## 개요
Baidu 경량 추론 엔진. 활동 저조(2026-04 마지막). ARM 수학 커널 위주로 읽음. 커밋 `8c07d68`.

## 기법
1. **코어 종류별 GEMM 분기** (`lite/backends/arm/math/packed_sgemm.cc`) — A53: 8x12/6x8 전용, A35·A73·작은 M: 4x8.
2. **prfm 프리페치** — 8행 각각 두 캐시라인.
3. **LLC 기반 N 블록**, 기본 512KB.
4. **활성 에필로그** flag_act.

## 반면교사
- 특정 고객 충돌 회피 분기 주석.

## 출처
- https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/arm/math/packed_sgemm.cc
