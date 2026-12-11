# siboehm/SGEMM_CUDA 분석

## 개요
FP32 SGEMM 을 12단계 커널로 최적화하는 교육용 저장소(블로그 siboehm.com/articles/22/CUDA-MMM 의 코드). 각 단계가 메모리 계층 한 칸씩 내려가는 요령 하나에 대응한다. 읽은 커밋 `5a7dcc5`.

## 속도 주장 (README, A6000, 4096³ FP32)
| 커널 | GFLOP/s | cuBLAS 대비 |
|---|---|---|
| 1 순진 | 309.0 | 1.3% |
| 2 전역 coalescing | 1986.5 | 8.5% |
| 3 공유메모리 캐시 | 2980.3 | 12.8% |
| 4 1D 블록타일 | 8474.7 | 36.5% |
| 5 2D 블록타일 | 15971.7 | 68.7% |
| 6 벡터 로드 | 18237.3 | 78.4% |
| 9 자동 튜닝 | 19721.0 | 84.8% |
| 10 워프타일 | 21779.3 | 93.7% |
| 11 2중 버퍼(손 분할) | 17278.3 | 74.3% |

## 기법
1. **3단 타일링** (`10_kernel_warptiling.cuh::wt::processFromSmem`) — 블록 타일 BM×BN 을 공유메모리에, 워프 타일 WM×WN, 스레드 타일 TM×TN 을 레지스터(regM/regN)로 올려 외적 누적. 공유메모리 1회 로드당 FMA 가 TM·TN 회라 산술 강도가 오른다. 4→5단계가 가장 큰 도약(2배).
2. **float4 로드 + A 전치 저장** (`wt::loadFromGmem`) — 전역은 128비트로 읽고 A 는 전치해서 공유메모리에 써서 내적 루프에서 연속 읽기.
   ```cpp
   const float4 tmp = reinterpret_cast<const float4*>(&A[(innerRowA+offset)*K + innerColA*4])[0];
   As[(innerColA*4+0)*BM + innerRowA + offset] = tmp.x;
   ```
3. **뱅크 충돌 제거** — 7번은 Bs 저장 주소 선형화, 8번은 행 끝 5열 패딩(`Bs[BK*(BN+extraCols)]`). `scripts/bank_calc.py` 로 뱅크 계산.
4. **자동 튜닝** (`scripts/kernel_10_autotuner.sh`) — BK·BM·BN·WM·WN·WNITER·TM·TN·스레드 수 격자에서 제약을 만족하는 조합만 상수 치환 후 빌드·측정. A100/A6000 상수가 따로 있다(장비별 최적 다름).
5. **템플릿 상수 + `__launch_bounds__`** — 결과 배열이 레지스터에 머문다.
6. **2중 버퍼** — 스레드 절반 로드/절반 계산 방식은 오히려 느렸다(반면교사). 하드웨어 비동기 복사가 필요.

## 검증·측정
- `runner.cu::verify_matrix` 로 cuBLAS 결과와 원소 비교(허용 0.01).
- `sgemm.cu` 는 cudaEvent 로 50회 평균, 사전 1회 실행.

## 반면교사
- 손으로 역할 분할한 2중 버퍼(11번)는 워프타일보다 20% 느림.
- 텐서코어 미사용 — 실제 학습용 GEMM 은 CUTLASS/Triton 쪽 참조.

## 학습에 쓰는 법
커스텀 CUDA 커널(시뮬 스텝 안 소형 행렬, 정책 첫 층)을 짤 때 이 순서대로: coalescing → 공유메모리 → 레지스터 타일 → 벡터 로드 → 뱅크 충돌 → 튜닝. 매 단계 ncu 로 확인.

## 출처
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/README.md
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/10_kernel_warptiling.cuh
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/8_kernel_bank_extra_col.cuh
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/11_kernel_double_buffering.cuh
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/scripts/kernel_10_autotuner.sh
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/runner.cu
