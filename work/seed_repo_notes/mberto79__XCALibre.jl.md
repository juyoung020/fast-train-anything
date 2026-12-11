# mberto79/XCALibre.jl

- 분야: 비구조 유한체적 CFD (비압축·압축, RANS/LES) / Julia, KernelAbstractions로 CPU·GPU

## 속도 주장
- 행렬 저장 CSC → CSR, 행 기준 커널 재작성 후 **RTX 2060에서 v0.3.2 단일코어 대비 약 17배** (500k 셀 3D BFS, `docs/src/benchmarks.md`)

## 속도를 낸 방법
1. **혼합 정밀도 반복 개선** (`src/Solve/Solve_1_mixed_precision.jl`, `MixedF32`/`MixedF16`): 잔차 r=b−Ax와 갱신 x+=d는 FP64, 행렬·전처리·Krylov는 FP32 → 반복당 메모리 트래픽 절반. FP32 한 번으로는 잔차를 약 1e-5 이상 못 줄여 rtol까지 보정 반복
2. **생성 함수로 방정식 항 융합** (`src/Discretise/Discretise_2_generated_distretisation.jl`): `@generated _scheme!`이 항 튜플(Time+Divergence+Laplacian…)을 컴파일 타임에 풀어 셀당 커널 하나 `@kernel _discretise_scalar_model!`
3. **CSR + 행 기준 커널** (위 17배의 원인)
4. NUMA first-touch (`src/Multithread/firsttouch.jl`, CPU 전용)

## 검증
- `examples/transient_verification/`: Δt를 절반씩 줄이며 관측된 시간 차수(Euler 1.0, CN 2.0)를 표로
