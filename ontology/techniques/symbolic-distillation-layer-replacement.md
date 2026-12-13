# Capture trained block I/O with forward hooks and find per-output-dimension formulas with PySR (`symbolic-distillation-layer-replacement`)

- Category: `model-reduction`
- Bottleneck: `compute-bound`, `launch-overhead`
- Repositories: 1

Also known as: Capture a trained block's inputs/outputs with a forward hook, find per-output-dimension expressions with PySR, replace the block forward with a sympy lambdify("torch") function

## Cases

### [astroautomata/SymTorch](../../analyses/astroautomata__SymTorch.md)

- Evidence: [src/symtorch/SymbolicModel.py · SymbolicModel._capture_layer_output (register_forward_hook)](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py), [src/symtorch/SymbolicModel.py · SymbolicModel._get_equation (lambdify(vars_sorted, expr, "torch"))](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py), [src/symtorch/SymbolicModel.py · SymbolicModel.switch_to_symbolic / forward](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py)
- Use in training: Estimated: replacing small learned surrogates inside an env (e.g. aero coefficient MLP) with closed-form expressions eases kernel generation and CUDA porting and lightens rollouts.
- Pitfalls: Calls an expression per output dimension in a Python loop and torch.stack; many dimensions mean more launches.
- Pitfalls: Accuracy changes by the expression approximation error. PINN case MSE is recorded only in mse_losses.json.

```
f = lambdify(vars_sorted, expr, "torch")
...
result = equation_func(*selected_inputs)   # torch backend, stays on device
```

