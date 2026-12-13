# Project parameter-affine operators onto the basis offline; online does only small dense computations (`offline-online-projection`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Project parameter-affine-decomposed operators onto the basis in advance (offline) so online is only small dense computation

## Cases

### [pymor/pymor](../../analyses/pymor__pymor.md)

- Evidence: [src/pymor/algorithms/projection.py · project / ProjectRules.action_LincombOperator](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/projection.py), [src/pymor/algorithms/preassemble.py · preassemble](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/preassemble.py)
- Use in training: When putting a high-fidelity PDE/structural sim into an RL environment, project the parameter-affine terms offline to make per-step cost the reduced dimension.
- Pitfalls: Non-affine nonlinear operators still need a full-dimension evaluation online even after projection -> EI is needed

```
def preassemble(obj):
    """Preassemble non-parametric operators.
    If `obj` is a non-parametric |Operator|, return `obj.assemble()` ..."""
```

