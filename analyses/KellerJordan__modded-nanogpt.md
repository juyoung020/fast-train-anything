# KellerJordan/modded-nanogpt — NanoGPT 스피드런

## 개요
8xH100으로 FineWeb 검증 손실 3.28에 가장 빨리 도달하는 경쟁. 기록마다 `records/track_1_short/<날짜>_<이름>/README.md` 와 로그가 남고, 현재 코드는 `train_gpt.py` + `track_1_short/` 패키지. `perf/` 모듈마다 "무엇을 대체 / 왜 빠름 / 불변식 / 출처" docstring이 있어 최적화 하나하나의 근거가 남아 있다.

## 속도 주장
| 주장 | 출처 |
|---|---|
| 8xH100 40초 미만(llm.c 재현 45분) | README.md |
| 330M 토큰 미만(llm.c 10B) | README.md |
| 별도 전치 패스 +10.7 s/실행 | perf/kernels/mlp.py |
| CUDA Graph 전체 ≈3.0 s/실행 절약 | perf/cuda_graphs/step_graphs.py |

## 기법
### 1. Muon → ANVIL (`optim/anvil.py`)
행렬 파라미터의 모멘텀을 5차 다항식(Polar Express 계수 재도출 6단)으로 직교화. 임베딩·헤드·스칼라는 Adam. 같은 모양 행렬을 "뱅크"로 묶어 bmm 배치 + 랭크별 슬라이스.

### 2. 대칭 Gram 커널 (`perf/kernels/polar_express.py`)
`A=XXᵀ`, `B=bA+cA²` 는 대칭이므로 대각선 위 타일만 계산, 레지스터 타일을 `output.T` 로 반대편에 저장 → GEMM 일 절반. `tl.swizzle2d(GROUP_SIZE_M=8)` 그룹 타일 순서로 L2 재사용. 타일은 H100 오토튠 하드코딩(K=768: 128×128×64, 4 stages, 8 warps).

### 3. 전 GEMM FP8 MLP (`perf/kernels/mlp.py`)
- 스케일: 입력 정적 2^-4(RMSNorm 뒤 max|x| ≤ √768 < 448·2^-4), 기울기 정적 2^-6(e5m2), 활성 post/dpre 는 에필로그 `tl.atomic_max` 로 이번 스텝 amax 기록 → 다음 스텝 스케일(지연 스케일링), 가중치는 한 스텝 늦은 스케일이라 12% 여유.
- 에필로그에서 다음 GEMM용 FP8 피연산자를 행 우선·전치 두 레이아웃으로 바로 기록(레지스터 tl.trans라 쓰기 비용만).
- relu(pre)를 저장하지 않고 e4m3 post에서 sqrt로 복원.
- 함정: e4m3fn 오버플로=NaN → 캐스트 전 clamp, 기울기 GEMM은 fast accum 끔.

### 4. FP8 lm_head + 융합 CE (`perf/kernels/cross_entropy.py`)
e4m3 로짓 → NVRTC CUDA 커널 1개가 softcap(A·σ((z+B)/C)), MTP 가중 손실, e5m2 로짓 기울기를 한 패스. softcap 상한 A를 고정 최대로 써서 온라인 최대 생략. σ 캐시는 fp16(bf16은 1-σ→0).

### 5. CUDA Graph 전체 + 주소 조사 (`perf/cuda_graphs/`)
StepGraphKey(shape·특수화 값)별 정·역방향 그래프, 옵티마이저 뱅크 그래프, FP8 가중치 갱신 그래프. 첫 방문 캡처, 두 번째 방문 eager 손실 비교, seal 후 미캡처는 치명. 리셋 전후 `data_ptr` 조사로 재바인딩 차단.

### 6. 핀 메모리 링 (`perf/pinned_batches.py`)
pageable `non_blocking` 은 드라이버 스테이징으로 호스트가 막힘 → 16슬롯 핀 링, 슬롯별 이벤트.

### 7. 명시적 통신 스케줄 (`optim/anvil.py`, `perf/deferred_gathers.py`)
reduce_scatter/갱신/all_gather 순서를 직접 짜고, 희소 행(n-gram 테이블·value embed) 교환을 그 사이에 끼움. 임베딩·헤드는 2스텝 기울기 누적.

### 8. 그 밖의 학습 레시피
배치·시퀀스 길이·창 크기 스케줄, 문서 경계(BOS) 정렬, 꼬리 EMA, 샘플드 softmax, 해시 bigram 임베딩 샤딩 등(README 목록).

## 검증·측정
- 그래프 자기검사(eager 손실 대조).
- 기록마다 여러 시드 `statistics.md` 로 목표 손실 통계적 유의성.
- 컴파일·워밍업은 시간 밖.

## 반면교사
- inductor coordinate_descent_tuning: 컴파일 30분이라 금지.
- 독립 전치 커널 +10.7 s.

## 학습에 쓰는 법
RL·작은 모델 학습에서 (1) 스텝 전체 그래프 캡처 + 핀 링 입력, (2) Muon류 옵티마이저로 표본 효율, (3) 대형 출력층 손실 융합, (4) 각 최적화에 "대체·이유·불변식" 문서화.

## 출처
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/README.md
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/train_gpt.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/optim/anvil.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/polar_express.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/mlp.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/cross_entropy.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/cuda_graphs/step_graphs.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/cuda_graphs/baked_addresses.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/pinned_batches.py
