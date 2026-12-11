# 연립 유도계수 반복 대신 유입각 φ 1변수 잔차로 재정식화, 사분면 순서대로 괄호 찾고 Brent로 근 찾기(수렴 보장) (`scalar-residual-bracketed-root`)

- 분류: `algo-selection`
- 병목: `branch-divergence`, `correctness-risk`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [byuflowlab/CCBlade.jl](../../analyses/byuflowlab__CCBlade.jl.md)

- 근거: [src/CCBlade.jl · solve / firstbracket / residual_and_outputs](https://github.com/byuflowlab/CCBlade.jl/blob/2a3838d10703d805d5b864de95165a57a09b6bbb/src/CCBlade.jl)
- 효과: claim: Methodology is provably convergent; source: README.md; conditions: Ning 2014(we.1636) 방법 기반
- 학습에 쓰는 법: 환경 안 프롭·로터 공력 모델을 고정점 반복(발산·반복 수 들쭉날쭉) 대신 1변수 괄호 근찾기로 바꾸면 항상 수렴하고 반복 수 상한이 생겨 배치 실행에 유리하다
- 함정: 괄호를 못 찾으면 경고 후 0 하중 반환 — npts를 늘려 재시도 가능
- 함정: 사분면 경계(±π/2)에서 특이점 → epsilon 오프셋

```
success, phiL, phiU = firstbracket(phi -> residual(phi, xv, pv), phimin, phimax, npts, backwardsearch)
function solve(x, p)
    phistar, _ = FLOWMath.brent(phi -> residual(phi, x, p), phiL, phiU)
    return phistar
end
```

