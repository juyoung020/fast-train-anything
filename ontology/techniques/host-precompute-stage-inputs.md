# RK4 각 단계의 시각·제어 입력을 호스트에서 미리 보간해 배열로 전달(jit 안 데이터 의존 분기 제거) (`host-precompute-stage-inputs`)

- 분류: `divergence`
- 병목: `branch-divergence`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- 근거: [src/aeroid/autodiff.py · _JaxRollout.__init__ (stage_times, stage_controls)](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/autodiff.py)
- 학습에 쓰는 법: 녹화된 조종 입력·바람 시계열을 쓰는 시뮬은 하위 스텝별 입력을 미리 펼쳐 커널/jit 안에서 탐색·보간 분기를 없앤다.

```
# host-side precomputation: RK4 stage times and controls for every
# interval and substep -> no data-dependent control flow inside jit
stage_controls[k, i, stage] = interpolant(float(t_stage))
```

