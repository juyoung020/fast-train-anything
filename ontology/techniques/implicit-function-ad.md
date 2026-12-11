# 안쪽 풀이를 미분 가능한 연산자(Callback)로 감싸 해 위치에서 야코비안·헤시안 제공 (`implicit-function-ad`)

- 분류: `differentiation`
- 병목: `memory-capacity`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 근찾기 반복을 AD로 추적하지 않고 음함수 정리(ImplicitAD.implicit)로 해의 도함수 계산 / 안쪽 풀이를 미분 가능한 연산자(Callback)로 감싸 해 위치에서 야코비안·헤시안 제공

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

### [nasa/condor](../../analyses/nasa__condor.md)

- 근거: [src/condor/solvers/casadi_warmstart_wrapper.py · construct_jacobian_and_callback / eval_jacobian / eval_hessian](https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/casadi_warmstart_wrapper.py)
- 학습에 쓰는 법: 중첩 최적화에서 안쪽 해를 다시 풀지 않고 마지막 해에서 민감도를 계산해 바깥 기울기 비용을 줄인다.
- 함정: last_p 와 같을 때만 저장된 해를 쓰고, 다르면 추정 초기값에서 야코비안을 계산 — 해가 아닌 점의 민감도일 수 있음(코드 주석: 'try to update guess?')

```
def eval_jacobian(self, run_p):
    if np.all(self.last_p == run_p):
        jac_x, jac_p = self.placeholder_jacobian(self.last_x, run_p, [])
```

