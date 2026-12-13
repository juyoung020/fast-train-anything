# KPLS: a few PLS components reduce correlation-length hyperparameters from d to n_comp (`pls-projected-kriging`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: KPLS - reduce the number of correlation-length hyperparameters from d to n_comp with a few PLS principal components

## Cases

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- Evidence: [smt/surrogate_models/kpls.py · KPLS (n_comp, eval_n_comp, Wold R criterion)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/kpls.py), [smt/surrogate_models/krg_based/distances.py · componentwise_distance_PLS](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/distances.py)
- Use in training: In surrogates for tens-of-dimension training settings and design variables, cut likelihood-optimization variables to a few to speed GP training.
- Pitfalls: Usable only with abs_exp/squar_exp/pow_exp correlation functions (code comment)
- Pitfalls: Automatic n_comp estimation (eval_n_comp) costs extra

