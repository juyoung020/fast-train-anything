# 근찾기 반복을 AD로 추적하지 않고 음함수 정리(ImplicitAD.implicit)로 해의 도함수 계산 (`implicit-function-ad`)

- 분류: `differentiation`
- 병목: `memory-capacity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [byuflowlab/CCBlade.jl](../../analyses/byuflowlab__CCBlade.jl.md)

- 근거: [src/CCBlade.jl · phistar = implicit(solve, residual, xv, pv)](https://github.com/byuflowlab/CCBlade.jl/blob/2a3838d10703d805d5b864de95165a57a09b6bbb/src/CCBlade.jl)
- 학습에 쓰는 법: 미분 가능 시뮬 안에 반복 풀이(근찾기·암시적 적분)가 있으면 반복을 펼쳐 역전파하지 말고 수렴해에서 음함수 정리로 기울기를 구해 메모리·시간을 아낀다
- 함정: 잔차의 φ 편미분이 0에 가까우면 도함수가 나빠진다(추정)

```
if implicitad_option
    phistar = implicit(solve, residual, xv, pv)
else
    phistar = solve(xv, pv)
```

