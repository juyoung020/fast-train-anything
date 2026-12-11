# juyoung020/jsbsim-f16-cuda (우리 저장소, 기준점)

- 분야: 고정익 비행 동역학 / 손으로 쓴 CUDA 커널 (NVRTC)
- 라이선스: GPL-3.0

## 무엇을 시뮬레이션하나
- JSBSim 1.3.0 `f16.xml`을 그대로 옮김: FLCS, 공력 테이블 전체, F100-PW-229 엔진, 연료 탱크
- JSBSim 적분기: 속도는 관성계 AB2, 위치는 AB3
- 물리 주기 120 Hz
- 지구: 기준 위도 둘레 평면 지구 + 자전 항 (둥근 지구 아님)

## 속도 주장
| 항목 | 값 |
|---|---|
| 원문 | "2.95 billion aircraft-frames/s ... on one GPU" |
| 장비 | RTX 5070 Ti, Ryzen 9 9950X |
| 배치 | 262,144기 |
| 정밀도 | float32 |
| 한 프레임 | 비행기 1대의 1/120 s 물리 스텝 (호출 1번에 6프레임) |
| 측정 범위 | 물리만 (`docs/benchmarks.md`) |
| 비행 시간 환산 | 2.95 G / 120 = **24.6 M 기·초/s** |

비교 수치 (README):

| 시뮬레이터 | aircraft-frames/s | JSBSim 1코어 대비 |
|---|---|---|
| JSBSim 1.3.0, 1 프로세스 | 122 k | 1× |
| JSBSim 1.3.0, 32 프로세스 | 2.38 M | 20× |
| torch CPU, 16,384기, 16 스레드 | 0.86 M | 7.0× |
| torch GPU + CUDA graph, 262,144기 | 33.8 M | 277× |
| **CUDA 커널, 262,144기** | **2.95 G** | **24,100×** |

학습 전체(end-to-end): SB3 `SubprocVecEnv` 28 프로세스 ≈ 4,200 env-step/s → GPU 시뮬 65,472 env, 미니배치 65,536 = 525,692 env-step/s (**125×**). 물리를 CUDA 커널로 바꾼 뒤 1024×2 정책 기준 이터당 19.0 s → 15.6 s, 물리 비중 약 0.2 %.

## 속도를 낸 방법 (`jsbsim_f16_cuda/fused_core.py`)
- 스레드 1개 = 비행기 1대, 상태를 레지스터에 둔 채 커널 안에서 `for k < n_sub` 하위 스텝 반복
- 상태는 필드별 배열(SoA) + `__restrict__`
- `__launch_bounds__(128)`, `--fmad=false` (JSBSim과 비트 수준 대조용)
- 상수·계수 테이블은 모델 데이터에서 파이썬으로 생성 → NVRTC 런타임 컴파일 → 디스크 캐시 (빌드 단계 없음)

## 검증
- JSBSim 상태를 통째로 복사한 뒤 1프레임씩 비교 (`fdm_verify.py`), 조종면 오차 0
- 일부러 버그를 되살리는 `--negative` 검사로 검증기 자체를 검증

## 없는 것 (다른 저장소 대비)
- 레지스터 상한 스윕, 관측·보상·리셋 융합 커널(공개판), 둥근 지구(WGS84), CI, PyPI·Colab, Gym 환경·PPO 예제, 미분

## 추가 수치 (기법 보강 조사)
- 같은 수식을 torch 연산 + CUDA graph로 돌릴 때보다 융합 커널이 **87–227배** 빠름 (배치 크기별, `docs/benchmarks.md`)
- torch 백엔드에 CUDA graph 적용: 18.9 M → 33.8 M (1.8배). 단일 융합 커널에는 효과 거의 없음
- `--fmad=false`로 커널과 torch 상태 차이 5.3e-14(상대)
- 테이블: `bracket`(searchsorted 방식) + `lerp_t`/`interp2`, 같은 축 계수는 인덱스 한 번만 계산해 공유(`a1i`, `a2rt`)
- `reset(..., mask=)`가 호스트 동기화 없이 동작 → CUDA graph 안에 넣을 수 있음 (`docs/api.md`)
- 측정 원칙: 단위 aircraft-frames/s 고정, 워밍업 후 3초 이상, 두 번 중 좋은 값, Amdahl 공식으로 end-to-end 효과 별도 계산
