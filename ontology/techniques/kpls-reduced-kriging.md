# Reduce kriging hyperparameter dimension with KPLS (partial least squares) (`kpls-reduced-kriging`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

## Cases

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- Evidence: [sb_arch_opt/algo/arch_sbo/models.py · ModelFactory.get_kriging_model / get_md_kriging_model (kpls_n_comp, disabled when dims are few)](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/models.py)
- Use in training: Cut GP training time (likelihood optimization dimension) in high-dimensional HPO.
- Pitfalls: KPLS does not support hierarchy info, so ignore_hierarchy=True and categoricals become CONT_RELAX

