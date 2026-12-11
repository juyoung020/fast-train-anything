# microsoft/T-MAC

## 개요
저비트 가중치 LLM CPU 커널. 곱셈 대신 표 조회.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| 3B BitNet 1코어 20, 4코어 48 tokens/s, llama.cpp 대비 4~5배 | README.md | Surface Laptop 7 |
| fast-aggregation 추가 10~20 % | README.md | 정확도 손실 |

## 기법
1. **LUT GEMM** (`lut-based-lowbit-gemv`) — `python/t_mac/intrins/lut_ctor.cc`, `tbl.cc`:
   활성 4개 묶음의 ±조합 합 16개를 표로(대칭 `lut[g] = -lut[15-g]` 로 절반만 계산), 가중치 니블 = 인덱스, `vqtbl1q_u8` 로 16레인 동시 조회.
2. **반값 덧셈 합산** (`halving-add-fast-aggregation`) — `vrhaddq_s8`, 기본 꺼짐.
3. **장비별 튜닝 커널 배포** (`autotuning-codegen-per-device`) — `deploy/tuned/*/kcfg.ini`.

## 검증·측정
`tests/test_acc.py` 정확도, 스레드별 토큰/s, 전원 모드 고정(열 제한 시 기준선 불안정).

## 학습에 쓰는 법
1~2비트 양자화 정책의 엣지 추론. fast-aggregation 은 평가 점수로 판정.

## 출처
- https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/python/t_mac/intrins/tbl.cc
- https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/python/t_mac/intrins/lut_ctor.cc
- https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/README.md
