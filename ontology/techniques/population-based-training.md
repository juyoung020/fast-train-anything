# Search Dyna training hyperparameters during training with Ray Tune PBT (`population-based-training`)

- Category: `hyperparameter-optimization`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Search Dyna training hyperparameters during training with ray tune PBT

## Cases

### [nzolman/sindy-rl](../../analyses/nzolman__sindy-rl.md)

- Evidence: [sindy_rl/pbt_dyna.py · PBT Dyna run](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/pbt_dyna.py), [sindy_rl/config_templates/dyna_swimmer_pbt.yml · PBT config](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/config_templates/dyna_swimmer_pbt.yml)
- Use in training: Run several trainings at once and replace poorly performing trials with perturbed weights and settings of good trials.
- Pitfalls: Trials run serially if there are more trials than CPUs (README)

