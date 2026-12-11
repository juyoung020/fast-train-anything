# 수렴률(이전/현재 잔차)이 임계 이상이면 구조·공력 야코비안 갱신을 따로 생략하는 Newton chord (`jacobian-update-skipping`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [luizpancini/AeroBeams.jl](../../analyses/luizpancini__AeroBeams.jl.md)

- 근거: [src/SystemSolver.jl · skipJacobianUpdate / skipAeroJacobianUpdate (minConvRateJacUpdate)](https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/SystemSolver.jl)
- 학습에 쓰는 법: 스텝 안 뉴턴 풀이에서 비싼 야코비안(특히 공력 미분)을 수렴이 잘 될 때 재사용해 스텝 비용을 줄인다
- 함정: 수렴이 느려지면 다시 갱신하도록 임계값(>1) 설계 필요

```
s.convRate = s.ϵ_abs_previous / s.ϵ_abs
if method == :NewtonChord && s.iter > 1
    s.skipJacobianUpdate = s.convRate > minConvRateJacUpdate
    s.skipAeroJacobianUpdate = s.convRate > minConvRateAeroJacUpdate
```

