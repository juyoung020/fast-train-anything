# flame/how-to-optimize-gemm

## 개요
GotoBLAS/BLIS 방식 GEMM 최적화를 30여 단계 소스(MMult0 → MMult_4x4_15) 와 비교 그래프로 보여 주는 교재.

## 기법
- 1×4 → 4×4 레지스터 블록, 포인터 증가, `register` 변수, SSE2 `__m128d` 누산기 8개 (`register-blocked-microkernel`).
- mc=256, kc=128 블록 (`five-loop-gemm-blocking`).
- PackMatrixA/B (`gemm-operand-packing`).

## 검증·측정
`compare_matrices.c` 로 참조 대조, `test_MMult.c` GFLOPS, `figures/compare_*.png` 단계별 비교 — "한 번에 하나만 바꾸고 이전 단계와 그래프 비교" 라는 실험 방법 자체가 핵심.

## 출처
- https://github.com/flame/how-to-optimize-gemm/blob/40b1ec685db23e63ed92f3f60b0fef4cd193455d/src/MMult_4x4_15.c
- https://github.com/flame/how-to-optimize-gemm/wiki
