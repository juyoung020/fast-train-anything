# 칼만 필터 혁신을 잔차로 쓰는 예측오차법(PEM) (`pem-kalman-residual-sysid`)

- 분류: `problem-structure`
- 병목: `iteration-count`, `numerical-drift`, `sample-efficiency`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 칼만 예측오차(innovation) 기준 PEM + 불안정 벌점 + ML 재가중 / 칼만 필터 혁신을 잔차로 쓰는 예측오차법(PEM)

## 사례

### [JuliaControl/ControlSystemIdentification.jl](../../analyses/JuliaControl__ControlSystemIdentification.jl.md)

- 근거: [src/pem.jl · newpem (predloss, ml_reweight)](https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/pem.jl)
- 학습에 쓰는 법: 실측 비행 데이터로 동역학을 맞출 때 롤아웃 전체가 아니라 관측기 보정 1-스텝 예측오차를 손실로 써서 수렴을 안정시킨다.
- 함정: 시뮬레이션 오차(focus=:simulation) 대신 1-스텝 예측오차를 쓰면 긴 롤아웃 기울기 폭발이 없다. h 가 크면 비용 증가(docstring)
- 함정: 다출력은 weighting=:ml 로 공분산 화이트닝 재적합 반복

```
unstab = maximum(abs, eigvals(ForwardDiff.value.(syso.A - syso.K*syso.C))) >= 1
c1 + min(10*ForwardDiff.value(c1)*unstab, 1e6) + regularizer(p, syso)
```

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- 근거: [src/archimedes/sysid/_pem.py · forward](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/sysid/_pem.py), [src/archimedes/sysid/_pem.py · pem](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/sysid/_pem.py)
- 학습에 쓰는 법: 시뮬레이터 파라미터를 실측 로그에 맞출 때 순수 시뮬레이션 오차 대신 필터 혁신을 잔차로 쓰면 긴 궤적에서도 발산 없이 맞춰진다
- 함정: 기본 lm, 대안 BFGS/L-BFGS-B·IPOPT(limited-memory)

```
@compile(kind="MX")
def scan_fn(carry_flat, input): ...
carry, scan_output = scan(scan_fn, init_carry, xs=inputs)
x_hat, e = scan_output[:nx], scan_output[nx:]
```

