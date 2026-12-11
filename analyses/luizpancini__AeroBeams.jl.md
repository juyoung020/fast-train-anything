# luizpancini/AeroBeams.jl

commit `285efa818b70a610ab5d2fcfbece14340ec4bb72` · MIT · Julia · relevance: partial

## 개요
기하 정확 보 유한요소 + 동적 실속(Beddoes-Leishman 개선) 공력으로 공탄성(정적·동적·트림·고유값·플러터)을 푸는 Julia 패키지. 핵심은 `src/SystemSolver.jl` 의 비선형 풀이 운영.

## 속도 주장
없음.

## 기법
1. **희소 패턴 사전 구성 (sparsity-pattern-precompute, 새 기법)**: `src/Problem.jl` `initialize_jacobian_sparsity_pattern`.
2. **기호 분석 재사용 LU (lu-symbolic-reuse, 새 기법)**: `factorize_jacobian!` 에서 `lu!(luCache, J; reuse_symbolic=true)`, 실패(구조 변경) 시 `lu(J)`.
3. **야코비안 갱신 생략 (jacobian-reuse-heuristic, 새 기법)**: `convRate = ϵ_prev/ϵ`, `:NewtonChord` 에서 구조·공력 야코비안을 각각 임계값으로 생략.
4. **하중 연속법 + 스텝 반감 (load-continuation-step-halving, 새 기법)**: 실패 시 `σStep/2`, 이전 상태 복원, 최소 스텝 도달 시 중단.
5. **부분 수렴 인정 (partial-convergence-acceptance, 새 기법)**: 최대 반복에서 공력 상태 잔차 비율이 크면 진행.
6. 발산 조기 종료: `ϵ_abs > maxAbsErr || !isfinite` 면 즉시 반환.

## 검증
`checkJac` → `compare_jacobians` 해석 vs 유한차분.

## 출처
- https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/SystemSolver.jl
- https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/Problem.jl
