# Move linear constraints out of the user function as a constant Jacobian (`linear-constraint-separation`)

- Category: `problem-structure`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Take linear constraints out of the user function and use a constant Jacobian

## Cases

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- Evidence: [pyoptsparse/pyOpt_optimization.py · addConGroup(linear=True) / evaluateLinearConstraints](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimization.py), [pyoptsparse/pyOpt_optimizer.py · _masterFunc2 (at callCounter==0 checks that the user function does not return linear constraints)](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimizer.py), [pyoptsparse/pySNOPT/pySNOPT.py · __call__ (nnCon - callback only the nonlinear rows)](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pySNOPT/pySNOPT.py)
- Use in training: In design/control optimization, exclude linear constraints from callbacks and finite differences to cut expensive sim calls.

