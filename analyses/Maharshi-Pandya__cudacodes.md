# Maharshi-Pandya/cudacodes — 1050Ti softmax·SGEMV 단계별 작업 기록

## 개요
값싼 GPU(GTX 1050Ti) 하나로 메모리 한계 연산 두 개를 단계별로 최적화했다.
- softmax: naive → 온라인 → smem 축약 → 셔플 → 벡터화 → 블록 타일
- SGEMV: naive → 병합 워프 → 워프블록 → float4

GFLOPS 대신 "이론 대역폭 대비 %"로 판단한다.

## 속도 주장
| 대상 | 값 | 기준 | 조건 |
|---|---|---|---|
| softmax naive | 124.1 ms | | 1050Ti, 1024×32768 |
| softmax 온라인 | 88.1 ms | naive 대비 1.39배 | 같음 |
| softmax smem 축약 | 6.61 ms | PyTorch 7.226 ms | 같음 |
| SGEMV cuBLAS | 이론 대역폭 78.1 % | naive 14.46 % | 1050Ti |

## 기법
1. 온라인 softmax (online-softmax-flash-tiling): max와 합을 한 패스로 구해 입력 읽기를 3회에서 2회로 줄인다.
2. 블록 분할 + 축약 (warp-shuffle-reduction): 가장 큰 이득(88 → 6.6 ms)은 셔플이 아니라 "행 하나를 블록 전체가 병합해 읽기"에서 나온다. 그다음 smem 트리를 `__shfl_down_sync` 로 바꾼다.
3. float4 SGEMV (vectorized-128bit-loads): `reinterpret_cast<float4*>(matd + bid*N)` 로 4원소씩 적재한다.
4. 대역폭 % 지표 (effective-bandwidth-metric): cuBLAS도 78 %이므로 목표치는 실측 memcpy 상한으로 잡는다.

## 반면교사
- `softmax/kernels/blocktiling_5.cu` 의 `warpReduceMax` 에 return 문이 없다(정의되지 않은 동작). 참조 대조 테스트가 없으면 이런 버그가 남는다.
- 측정 로그에서 H2D 26 ms·D2H 37 ms가 커널 6.6 ms보다 크다. 전처리·후처리(전송)가 지배하므로 데이터는 GPU에 상주시켜야 한다.

근거: https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/softmax/README.md
