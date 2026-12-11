# 종축 힘·모멘트 2x2 CppAD 뉴턴(1단계)과 추력 1D 이분 탐색(2단계)으로 트림 문제를 차원 분해 (`decoupled-two-stage-trim`)

- 분류: `problem-structure`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- 근거: [Aetherion/FlightDynamics/Trim/TrimSolver.h · TrimSolver](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/FlightDynamics/Trim/TrimSolver.h)
- 학습에 쓰는 법: 결합된 비선형 평형·초기조건 탐색에서 물리적 약결합 변수를 분리해 소형 뉴턴 + 1D 이분 탐색으로 수렴 안정성과 속도를 높인다.
- 함정: 추력선이 무게중심을 통과하지 않는 기체에서는 추력과 피칭 모멘트가 결합되므로 순차 분해가 근사해가 될 수 있음

```
// Stage 1 -- find (alpha, de) from longitudinal force and moment balance (2x2 CppAD tape)
// Stage 2 -- derive required thrust from X-force balance, then bisection in pwr
```

