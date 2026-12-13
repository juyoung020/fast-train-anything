# mdolab/pyoptsparse

- Commit `bf14b601`, Python + Fortran wrapper, LGPL-3.0, 272 stars. A common interface for constrained nonlinear optimization (SNOPT, IPOPT, SLSQP, NSGA2, ...).
- relevance: partial: material for reducing the number of evaluations and linear-algebra cost in simulation-based design and identification optimization.

## Speed claims
None.

## Techniques
| id | Location | Key point |
|---|---|---|
| `sparse-jacobian-wrt` | `pyOpt_optimization.py::addConGroup` | Per-constraint wrt + fixed coo/csr pattern |
| `linear-constraint-separation` | `addConGroup(linear=True)`, `pySNOPT.py` (nnCon) | Linear constraints are excluded from callbacks and differencing |
| `objective-memo-cache` | `pyOpt_optimizer.py::_masterFunc2` | Reuse the function value for the same x (EPS tolerance); clear the gradient cache when x changes |
| `history-hotstart-replay` | `_setHistory`, `_masterFunc` | Replay the previous history in callCounter order, and do a real evaluation if x mismatches |
| `parallel-fd-gradient` | `pyOpt_gradient.py` | `mydvs = range(rank, ndvs, size)`, `Reduce(SUM)`, complex step |
| `decision-variable-scaling` | `addVar(scale)` | Condition-number improvement |
| `solver-warm-start` | `pySNOPT.py` | Start=Hot + restartDict |

```python
self.mydvs = list(range(self.comm.rank, ndvs, self.comm.size))
gobj[i] = np.imag(fobj_ph) / np.imag(sensStep)  # complex step
self.comm.Reduce(gobj.copy(), gobj, op=MPI.SUM, root=0)
```

## Pitfalls
- A hot start replays all the way only when the optimizer is deterministic.
- The sparsity pattern must not change during optimization.

## Verification
- `pyoptsparse/testing/pyOpt_testing.py` common test framework (per-optimizer solution and sensitivity comparison).

## Anti-patterns
- The built-in FD is a sequential loop: without MPI it runs as many simulations as there are variables.

## Sources
- https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimizer.py
- https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_gradient.py
- https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimization.py
- https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pySNOPT/pySNOPT.py
- https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_history.py
