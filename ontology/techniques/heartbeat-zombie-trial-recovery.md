# Per-trial heartbeat thread: mark lost trials FAIL to prevent retry/sampling bias (`heartbeat-zombie-trial-recovery`)

- Category: `hyperparameter-optimization`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Per-trial heartbeat thread - turn dropped trials into FAIL to prevent retries and sampling distortion

## Cases

### [optuna/optuna](../../analyses/optuna__optuna.md)

- Evidence: [optuna/study/_optimize.py · _run_trial](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/study/_optimize.py), [optuna/storages/_heartbeat.py · get_heartbeat_thread](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/_heartbeat.py)
- Use in training: So that dead training jobs on preemptible clusters do not stay RUNNING and distort the constant liar.

