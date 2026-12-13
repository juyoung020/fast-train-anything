# Assemble Jacobians from per-constraint dependent variables (wrt) and a fixed sparsity pattern (`sparse-jacobian-wrt`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Assemble the Jacobian from per-constraint dependent variables (wrt) and a fixed sparsity pattern

## Cases

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- Evidence: [pyoptsparse/pyOpt_optimization.py · Optimization.addConGroup (wrt, jac={'coo'|'csr'|'csc'}), _jac_map_coo_to_csr](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimization.py), [pyoptsparse/pyOpt_utils.py · convertToCOO / mapToCSC / scaleRows](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_utils.py)
- Use in training: When constraints depend on only some variables, as in trajectory optimization and system identification, tell SNOPT/IPOPT the block sparsity via wrt to cut linear-algebra cost.
- Pitfalls: The sparsity pattern must not change during optimization (docstring warning) - the pattern is assumed fixed

