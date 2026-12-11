# SLSQP(기울기) 후 그 해에서 Nelder-Mead(벌점) 다듬기 (`two-stage-gradient-then-simplex`)

- 분류: `algo-selection`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/MXMCPy](../../analyses/nasa__MXMCPy.md)

- 근거: [mxmc/util/generic_numerical_optimization.py · perform_slsqp_then_nelder_mead](https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/util/generic_numerical_optimization.py)
- 학습에 쓰는 법: 기울기 방법이 제약 경계에서 흔들리면 그 해를 warm start 로 무기울기 단체법으로 마무리한다.

```
slsqp_result = _slsqp(bounds, constraints, initial_guess, obj_func_and_grad)
if slsqp_constr_violated: nm_initial_guess = initial_guess
else: nm_initial_guess = slsqp_result.x
nm_x = perform_nelder_mead(bounds, constraints, nm_initial_guess, obj_func)
```

