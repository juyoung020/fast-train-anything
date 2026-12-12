# 학습된 블록의 입출력을 forward hook 으로 잡아 PySR 로 출력 차원별 수식을 찾고 (`symbolic-distillation-layer-replacement`)

- 분류: `model-reduction`
- 병목: `compute-bound`, `launch-overhead`
- 사용 저장소: 1개

다른 이름: 학습된 블록의 입출력을 forward hook 으로 잡아 PySR 로 출력 차원별 수식을 찾고, sympy lambdify("torch") 함수로 블록 forward 를 교체

## 사례

### [astroautomata/SymTorch](../../analyses/astroautomata__SymTorch.md)

- 근거: [src/symtorch/SymbolicModel.py · SymbolicModel._capture_layer_output (register_forward_hook)](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py), [src/symtorch/SymbolicModel.py · SymbolicModel._get_equation (lambdify(vars_sorted, expr, "torch"))](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py), [src/symtorch/SymbolicModel.py · SymbolicModel.switch_to_symbolic / forward](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py)
- 학습에 쓰는 법: 추정: 환경 안의 작은 학습된 대리모델(예: 공력 계수 MLP)을 닫힌 수식으로 바꾸면 커널 생성·CUDA 이식이 쉬워지고 롤아웃이 가벼워진다.
- 함정: 출력 차원마다 파이썬 루프로 수식을 호출하고 torch.stack — 차원이 많으면 런치가 늘어난다.
- 함정: 수식 근사 오차만큼 정확도가 바뀐다. PINN 사례 MSE 는 mse_losses.json 에만 기록.

```
f = lambdify(vars_sorted, expr, "torch")
...
result = equation_func(*selected_inputs)   # torch backend, stays on device
```

