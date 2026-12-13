# Interleave decision variables in stage order (X_k, T_k, U_k) so OCP block structure is auto-detected (`stagewise-variable-ordering-for-structure-detection`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Interleave decision variables in stage order (X_k, T_k, U_k) so the OCP block structure is auto-detected

## Cases

### [jgillis/fatrop_demo](../../analyses/jgillis__fatrop_demo.md)

- Evidence: [fatrop_nlpsol.py · for k in range(N+1): x.append(X); x.append(T); x.append(U)](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py), [ipopt_nlpsol.py · x = [T] + X + U (Ipopt version uses a structure-agnostic order)](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/ipopt_nlpsol.py)
- Use in training: When generating data with an MPC teacher or trajectory optimization during policy learning, order variables by stage and use a structure-exploiting solver (FATROP/acados) for solves linear in horizon length.
- Pitfalls: Grouping as [T, X0..XN, U0..UN-1] like the Ipopt version hides the stage structure FATROP's Riccati recursion needs
- Pitfalls: Use debug=True to dump detection-failure rows to a file, and overlay expected blocks (A,B,C,D,I) with the actual sparsity pattern via debug_fatrop.py to find the cause

```
for k in range(N+1):
    sym = ca.MX.sym("X",nx); x.append(sym)
    sym = ca.MX.sym("T");    x.append(sym)
    if k<N:
        sym = ca.MX.sym("U",nu); x.append(sym)
...
options["structure_detection"] = "auto"
```

