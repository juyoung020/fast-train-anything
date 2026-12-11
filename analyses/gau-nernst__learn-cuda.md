# gau-nernst/learn-cuda — 단계별 %SOL 표가 있는 CUDA 커널 학습 기록

## 개요
축약, softmax, matmul(SIMT, SM80 mma, SM100 tcgen05, SM120, CDNA3), flash attention, FP6, GEMV, LLM 디코드 메가커널. 각 폴더 README에 "단계 → TFLOPS(%SOL)" 표가 있어 요령 하나의 효과를 바로 비교할 수 있다. 블로그 https://gau-nernst.github.io/tcgen05.

## 속도 주장 (발췌)
| 대상 | 단계 | 값 | 조건 |
|---|---|---|---|
| SM80 matmul | v3 패딩 → v4 스위즐 | A100 53.5% → 61.2% SOL | BF16 4096³ |
| SM80 matmul | v6 2단 파이프라인 | A100 70.8% SOL (cuBLAS 78.3%) | |
| SM100 matmul | v1a 16B TMA → v2a 128B TMA | 256 → 699 TFLOPS | B200 |
| SM100 matmul | v3 파이프 914 → v4 워프 특화 1054 → v5 2-SM 1170 → v6 지속 1273 → v7c 1326 | cuBLAS 1359 | |
| attention | v1 68.2% → v2 스위즐 86.5% → v6 TMA 3단 96.97% SOL | 5090 400W | |
| sum | v2 트리 26.05us → v3 coarsening 15.36us | 4070Ti S | |
| softmax M=1,N=128256 | split 11.26us vs PyTorch 31.74us | | |
| 디코드 | 838 tok/s vs vLLM 616 | 5090, Qwen3-0.6B | 엄밀하지 않음 |

## 기법
- **smem-swizzle-bank-conflict**: `col ^= (row % 8) / max(128/STRIDE, 1)` 16B 단위 XOR. 주소는 루프 밖 선계산.
- **multistage-async-copy-pipeline**: cp.async 2~4단, TMA 3단. 단 수는 전력·버전에 따라 최적이 바뀜.
- **tensor-core-mma-fragments**: ldmatrix.x4 + mma.m16n8k16, cvta 32비트 smem 주소.
- **warp-specialized-producer-consumer** (tcgen05): TMEM(128 lane x 512 col, 32비트) 누산기, tcgen05.ld는 워프당 32 lane만 → 에필로그에 4워프 필요. mbarrier 도착 수·tx 수 규칙 정리.
- **persistent-tile-scheduler**: 148 → 128 블록이 4096에서 +1.8%, 8192에서 -3.5% — 크기별.
- **l1-no-allocate-epilogue**: +0.8%.
- **thread-coarsening**, **split-reduction-two-stage**: 축약·softmax.
- **persistent-megakernel-taskgraph**: M=1 MLP를 GEMV 융합으로 H200 62.6us → 11.7us.

## 검증·측정
PyTorch 대조, %SOL 보고, ncu full set + 소스 import, compute-sanitizer.

## 반면교사
어텐션 v4→v5 진행이 새 시스템에서 재현 안 돼 표를 새로 씀. 최적화 결과는 드라이버·CUDA·전력과 함께 기록해야 한다.

## 학습에 쓰는 법
- 배치 1 행동 선택 추론 = 메모리 대역폭 문제 → GEMV 융합/메가커널.
- 큰 행동 공간 softmax(배치 작음) → split-N.
- 보상 축약 → coarsening이 대부분의 이득.

## 출처
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/README.md
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/common.h
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/README.md
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/07_attention/README.md
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/03_sum/README.md
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/04_softmax/README.md
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/12_megakernel/README.md
