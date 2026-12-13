# Treat multiple acquisition functions as multi-objective and propose batches from the Pareto front (`ensemble-acq-pareto-batch`)

- Category: `multi-objective`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Treat several acquisition functions as multi-objective and propose a batch from the Pareto set

## Cases

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- Evidence: [sb_arch_opt/algo/arch_sbo/infill.py · get_default_infill (EnsembleInfill([EI, LCB, PoI]), n_parallel) / SurrogateInfill.select_infill_solutions](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/infill.py)
- Use in training: When running n training jobs concurrently, pick n from the EI·LCB·PoI Pareto set to mix exploration and exploitation.

