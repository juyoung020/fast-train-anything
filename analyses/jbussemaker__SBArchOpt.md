# jbussemaker/SBArchOpt

- Commit `b7870504`, Python, MIT, 22 stars. Surrogate optimization of DLR system architectures (hierarchical, mixed discrete).
- relevance: partial: material for HPO/design search with expensive evaluations (simulation, training). No numerical acceleration.

## Speed claims
None.

## Techniques
### 1. Hidden-constraint prediction (`hidden-constraint-pov`)
- `hc_strategy.py::PredictionHCStrategy`: predicts the probability of validity (PoV) with a random forest/GP classifier, then either the `min_pov - pov` inequality constraint (default min_pov 0.25) or `1-(1-f)*pov` weights the objective.
- Alternatives: Rejection, worst-value substitution (GlobalWorstReplacement).
- Use in training: avoid diverging training configurations in advance.

### 2. Hierarchical design-vector correction and imputation (`hierarchical-x-correction-imputation`)
- `design_space.py::correct_x/impute_x`, `correction.py::ClosestEagerCorrector`. Inactive variables set to fixed values → removes duplicate evaluation of the same architecture. The degree of hierarchy is measured with `imputation_ratio`.

### 3. KPLS Kriging (`kpls-reduced-kriging`)
- `models.py::get_md_kriging_model`: turned off if kpls_n_comp exceeds the dimension; with KPLS, hierarchy is ignored and categories are relaxed to continuous.

### 4. Ensemble acquisition batch (`ensemble-acq-pareto-batch`)
- `infill.py`: [EI, LCB, PoI] for single objective, two MinimumPoI kinds as objectives for multi-objective, and n_parallel points are selected by NSGA survival.

### 5. Saving and restart, extreme barrier (`checkpoint-restart-optimizer`, `failed-eval-penalty-value`)
- `storage_restart.py::ArchOptEvaluator`: pickle per batch (n_batch), failure-value barrier.

## Verification
- `sb_arch_opt/tests` unit tests. No performance measurements.

## Anti-patterns
- Simply rejecting failed points risks repeatedly proposing the failure region.

## Sources
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/hc_strategy.py
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/models.py
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/infill.py
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/design_space.py
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/correction.py
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/pymoo_interface/storage_restart.py
