# SciML/ModelingToolkit.jl 분석

- 커밋: a874c9604e6d7a5feb800c4f8a262ea8686bcff3 / 별 1.7k / 줄리아
- relevance: core (시뮬 모델을 "빠르게 풀리는 형태"로 컴파일하는 심볼릭-수치 컴파일러)

## 개요
비인과(acausal) 부품 연결로 만든 DAE 를 `mtkcompile` 이 구조 변환(별칭 제거 → Pantelides 지표 축소 → tearing/상태 선택)으로 줄이고, 줄어든 시스템의 RHS·야코비안·초기화 문제를 줄리아 코드로 생성한다. 속도는 "같은 물리를 더 적은 미지수·더 좋은 구조로 푸는 것"에서 나온다.

## 속도 주장
| 항목 | 값 |
|---|---|
| README | "automatically generate fast functions ... Jacobians and Hessians ... automatically sparsifying and parallelizing" — 수치 없음 |
| 벤치 | `benchmark/benchmarks.jl` 항목만 있고 결과 수치는 저장소에 없음 |

## 기법
### 1. 구조 변환으로 미지수 줄이기 (problem-structure)
- 병목: 큰 DAE 를 그대로 암시적 적분하면 매 스텝 큰 뉴턴 풀이.
- 위치: `src/structural_transformation/symbolics_tearing.jl` `LinearBlockTearing`, `src/systems/alias_elimination.jl`, `pantelides.jl`.
- 핵심 발견: 큰 **선형** SCC 를 tearing 하면 반복 변수 몇 개로 나머지를 재귀식으로 표현하게 되는데, 조건수가 블록 크기에 지수적으로 나빠진다. 그래서 `max_linear_scc_tearing` 보다 큰 선형 블록은 풀지 않고 비선형 풀이기(선형 풀이)에 통째로 넘긴다.
- 학습에 쓰는 법: 학습 환경 동역학이 제약(DAE)을 가지면 구조 변환된 ODE 로 바꾼 뒤 그 RHS 를 GPU 커널 등으로 옮긴다.

### 2. SCC 블록 비선형 풀이
- `src/problems/sccnonlinearproblem.jl`: 큰 비선형계를 강연결성분으로 쪼개 순서대로 풀고, 앞 블록 해를 `p.caches` 버퍼에 복사(`__explicitfun_copy_states_helper`)해 뒤 블록에 넘긴다.
- 리셋 때 트림/초기화를 반복하는 학습 루프에 유용.

### 3. 해석 희소 야코비안 코드 생성
```julia
for ieq in 1:neqs
    for ivar in 𝑠neighbors(graph, ieq)
        nivar = get(var2idx, ivar, 0); nivar == 0 && continue
        push!(I, ieq); push!(J, nivar)
return sparse(I, J, true, neqs, neqs)
```
- tearing 그래프에서 희소 패턴을 바로 뽑아 심볼릭 미분 없이 패턴을 얻는다. 식 수가 그래프와 다르면(추가 pass) 안전하게 포기.
- `jac=true, sparse=true` 로 Brusselator 2D(N=32) 예제에서 해석 희소 야코비안 사용(`docs/src/examples/sparse_jacobians.md`).

### 4. SemilinearODE 분할 (A·x + xᵀBx + C)
- `calculate_semiquadratic_form` 가 RHS 를 선형·2차·나머지로 분해, 선형부는 상수 행렬 파라미터로, 나머지는 SplitFunction 으로 IMEX 적분기에 넘긴다.

### 5. 사전 컴파일·생성 함수 처리
- 기본은 RuntimeGeneratedFunctions(world-age 회피). 패키지 이미지에 캐시하려면 `eval_expression=true, eval_module=@__MODULE__`.
- `GeneratedFunctionOptions{expression, wrap_gfw}` 를 타입 파라미터로 만들어 생성기 분기를 정적으로 처리(`codegen_utils.jl`).

### 6. 타입별 파라미터 버퍼
- `IndexCache` 가 tunable/constant/discrete/nonnumeric/caches 로 버퍼를 나눠, AD 는 tunable 평탄 벡터만 다룬다.

## 검증·측정
- `test/scc_*_regression.jl` 다수, `test/structural_transformation/tearing.jl`.
- `.github/workflows/benchmark.yml`: PR 의 base·head 를 각각 체크아웃해 벤치 비교 댓글(julia 1, lts). 벤치 전 첫 호출로 컴파일 시간 제거.

## 반면교사
- 함수 안 `eval` 후 즉시 호출 → world-age 오류(문서에 명시).
- 큰 선형 블록 tearing → 조건수 폭증(코드 주석).

## 출처
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/structural_transformation/symbolics_tearing.jl
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/problems/sccnonlinearproblem.jl
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/systems/codegen.jl
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/lib/ModelingToolkitBase/src/systems/index_cache.jl
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/docs/src/basics/Precompilation.md
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/benchmark/benchmarks.jl
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/.github/workflows/benchmark.yml
