# libxsmm/libxsmm

## 개요
작은 GEMM·원소별 연산을 실행 시 형태 특화 기계어로 생성하는 라이브러리, TPP 참조 구현.

## 범위(README)
"(M N K)^(1/3) <= 64" 정도. 다단계 블록킹 없음, 큰 크기는 코드 폭증.

## 기법
- `runtime-jit-asm-kernel`: `src/generator_gemm_avx512_microkernel.c`, `src/generator_gemm_aarch64.c` — m/n 블록 누산기, 완전 언롤.
- `jit-kernel-compile-cache`: `src/libxsmm_main.c` 서술자 CRC32 → 레지스트리 선형 탐사.
- `batch-reduce-gemm`: BRGEMM TPP.
- `software-prefetch-distance`: 생성 시 prefetch 제어.

## 학습에 쓰는 법
다물체 동역학의 6×6 블록, FEM 요소 행렬, 소형 MLP 층처럼 형태가 고정된 작은 곱을 dispatch 1회 후 함수 포인터로 반복 호출.

## 출처
- https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/README.md
- https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/libxsmm_main.c
- https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/generator_gemm_avx512_microkernel.c
