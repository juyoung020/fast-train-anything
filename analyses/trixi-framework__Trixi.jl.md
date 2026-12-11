# trixi-framework/Trixi.jl 분석

## 개요
Julia 적응 고차 DG 보존법칙 해석기(오일러·MHD·천수 등). 메쉬: Tree/Structured/Unstructured/P4est/T8code. CPU 스레딩·SIMD 와 KernelAbstractions GPU(CUDA/ROCm/Metal) 백엔드를 함께 유지하며 성능 측정 문화가 매우 체계적. commit a86977a.

## 속도 주장
고정 수치 발표 없음. 성능은 PID 지표로 측정하고 CI 이력 대비 임계로 관리.

## 기법
| 기법 | 위치 | 요지 |
|---|---|---|
| 경량 스레드 풀 | src/auxiliary/auxiliary.jl `@threaded` | Polyester `@batch`(스케줄러 우회), 1스레드면 직렬 |
| 무할당 다차원 재해석 | src/solvers/dg.jl `wrap_array` | 평탄 u_ode → StaticInt 크기 PtrArray |
| 대칭 2점 플럭스 절반 | src/solvers/dgsem_tree/dg_2d.jl `flux_differencing_kernel!` | ii>i 만 계산, 대각 0 생략 |
| GPU 순환 half sweep | src/solvers/dgsem_p4est/dg_3d_gpu.jl | 오프셋 1..N/2 순환, 공유메모리로 상대 쌍 교환, 짝수 N 대척 1/2 |
| 커널 변형 선택 | dgsem.jl HalfSweep/FullSweep/FullSweepGlobal, `Tuning` | 공유메모리 48/64 KiB·워크그룹 1024 검사 후 경고 |
| 리셋 커널 제거 | src/solvers/dg_gpu.jl | 특화 볼륨 커널이 du 를 set 으로 덮어씀 |
| 생성 SIMD 커널 | dgsem_structured/dg_3d_turbo.jl | `@generated` + `@turbo`, cons2turbo 사전계산 |
| FMA opt-in | `@muladd begin` (핫 파일 전부) | Julia 기본 FMA 꺼짐 |
| 명시 검사 후 inbounds | `@boundscheck check_axes` → `@inbounds` | 전역 끄기 금지 |
| FP32 GPU | docs/src/heterogeneous.md | f0 리터럴, dt=1 정수 |
| PERK 적분 | time_integration/paired_explicit_runge_kutta | 안정성 다항식 최적화(Convex+ECOS) |
| 엔트로피 기반 국소 안정화 | dgsem/calc_volume_integral.jl | 잔차>0 인 요소만 안정화 적분 |

핵심 발췌(GPU half sweep):
```julia
for offset in 1:half_nnodes
    weight = (even_nodes && offset == half_nnodes) ? 0.5f0 : 1.0f0
    ii = mod(i - 1 + offset, NNODES) + 1
    ... flux_local[v, i, j, k] = fluxtilde1[v]
    @synchronize
    iib = mod(i - 1 - offset, NNODES) + 1
    du_local += (weight*D[i,ii])*fluxtilde1 + (weight*D[i,iib])*flux_local[:, iib, j, k]
    @synchronize
end
```
학습 적용: 개체 내부 쌍 상호작용을 블록에 나눌 때 삼각 루프(스레드마다 반복 수 다름) 대신 순환 오프셋 → 균등 부하, 플럭스는 공유메모리로 상대에게 전달.

## 검증·측정
- PID = t_wall·ranks·threads/(DOF·RHS 호출), time/DOF/RHS(RHS만). 분석 콜백 시간 제외, 첫 PID 버림.
- `.github/hpc-benchmark.yml`: "GPU * PID" 120 % 경고/200 % 실패, "* PID" 130 %/200 %.
- PkgBenchmark judge vs main, BenchmarkTools 로 rhs! 중앙값·할당 비교.
- GPU 벤치: tspan 1e-14 워밍업(Float64·Float32 둘 다), maxiters 50, metrics.out JSON.
- 엘릭서 오차 회귀 테스트, 수렴 차수.

## 반면교사
- 전역 `--check-bounds=no`.
- PtrArray + Threads.@threads → 무작위 정확히 5초 지연.
- GPU 타이머 동기화를 운영 실행에 남겨 둠.

## 출처
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/auxiliary/auxiliary.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dg.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dg_gpu.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_tree/dg_2d.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_p4est/dg_3d_gpu.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_structured/dg_3d_turbo.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem/calc_volume_integral.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/performance.md
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/heterogeneous.md
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/.github/hpc-benchmark.yml
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/benchmark/CUDA/run.jl
