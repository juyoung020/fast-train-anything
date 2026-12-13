# Replicate a global variable (final time T) per stage and tie with T_{k+1}=T_k equalities (`replicate-global-parameter-per-stage`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Duplicate the global variable (final time T) per stage and tie with T_{k+1}=T_k equalities

## Cases

### [jgillis/fatrop_demo](../../analyses/jgillis__fatrop_demo.md)

- Evidence: [fatrop_nlpsol.py · g.append(T[k+1]-T[k]); equality += [True]](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py), [fatrop_opti.py · opti.subject_to(T[k+1]==T[k])](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_opti.py)
- Use in training: When feeding trajectory optimization with time-optimal maneuvers or global parameters (mass, aero scale) to a structured solver, promote them to states and duplicate them to keep the block-banded structure.
- Pitfalls: If one global variable couples to all stages, the KKT matrix loses its banded structure and stage-wise factorization fails

```
g.append(X[k+1]-F(X[k],U[k],T[k]/N))   # multiple-shooting continuity
g.append(T[k+1]-T[k])                  # time-variable duplication
equality += [True]
```

