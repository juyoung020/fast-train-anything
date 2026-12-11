# salykova/matmul.c — 순수 C + AVX2로 BLAS 수준 SGEMM (BLIS 구조)

## 개요
어셈블리 없이 C 인트린식으로 BLIS 5중 루프를 구현. 튜토리얼 https://salykova.github.io/matmul-cpu 과 tutorial/ 폴더에 naive → pad → cache → micro → kernel → parallel 단계 헤더가 있다. README는 Ryzen 9700X·Core Ultra 265에서 OpenBLAS·MKL 비교 그래프만 제시(본문에 수치 없음 → speed_claims 비움).

## 기법
1. **register-blocked-microkernel**: 16x6 커널. 매 k마다 A 16개(ymm 2개) 적재, B 6개를 하나씩 broadcast, FMA 12개. 누산기 12 + A 2 + B 1 = ymm 15/16.
2. **gemm-operand-packing**: A는 16행 패널, B는 6열 패널로 k 순서대로 연속 재배치, 꼬리 0 패딩 → 마이크로커널은 항상 꽉 찬 16x6만 계산.
3. **cache-size-tile-selection**: MC=16·(40/T)·T, NC=6·(800/T)·T, KC=500. KC·16·4B ≈ 32KB(L1), MC·KC는 L2, NC·KC는 L3 대상(추정: BLIS 관례).
4. **masked-tail-handling**: 정렬된 int8 마스크 표에서 16-mr 위치를 잘라 maskload/maskstore.
5. **omp-schedule-hybrid-cores**: P/E 코어는 dynamic, AMD는 static/auto.

## 검증
naive OpenMP 결과와 비교(test.c).

## 반면교사
패킹 버퍼가 전역 정적 → 재진입 불가.

## 학습에 쓰는 법
CPU에서 도는 시뮬(강체·회로·작은 MLP)의 핫 행렬곱을 이 구조로 쓰면 BLAS 호출 오버헤드 없이 작은 크기에도 레지스터 상주. 마이크로커널 크기는 레지스터 수와 FMA 지연·처리량(ref__agner-fog)에서 역산.

## 출처
- https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/kernel.c
- https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/matmul.c
- https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/README.md
