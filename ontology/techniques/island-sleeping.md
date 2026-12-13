# Island sleeping (excluded once velocity stays below a threshold for a while) (`island-sleeping`)

- Category: `contact-collision`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Island-level sleeping (excluded once velocity stays below threshold for a while)

## Cases

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- Evidence: [src/dynamics/solver/islands/sleeping.rs · sleep_threshold / time_to_sleep](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/islands/sleeping.rs)
- Use in training: Exclude groups of resting bodies from the solver and broad phase
- Pitfalls: In RL training, sleep state can couple with policy actions and cause nondeterminism and response delay (estimated)

