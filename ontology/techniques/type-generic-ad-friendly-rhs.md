# 상태·파라미터 타입을 제네릭(TF)으로 두어 ForwardDiff/ReverseDiff 듀얼 수가 그대로 흐르게 (`type-generic-ad-friendly-rhs`)

- 분류: `differentiation`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [byuflowlab/SixDOF.jl](../../analyses/byuflowlab__SixDOF.jl.md)

- 근거: [src/SixDOF.jl · State](https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/src/SixDOF.jl), [test/testderiv.jl · wrapper](https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/test/testderiv.jl)
- 학습에 쓰는 법: 동역학 우변을 타입 제네릭으로 작성하면 같은 코드로 선형화·시스템 식별·미분 가능 시뮬 학습에 기울기를 얻는다.
- 함정: 출력 버퍼를 eltype(x)로 만들어야 듀얼 수를 담을 수 있음

```
struct State{TF}
ds = zeros(eltype(x[1]), 12)
sixdof!(ds, s0, params, time)
```

