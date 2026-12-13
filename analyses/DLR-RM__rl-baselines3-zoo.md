# DLR-RM/rl-baselines3-zoo analysis

- Commit d802099afb5ad62f75a0336e922416316162c07c / 2.9k stars / MIT / relevance: core

## Overview
SB3 training, evaluation and HPO framework. Per-environment tuned YAML, Optuna search with `train.py --optimize`, pretrained agents and large-scale benchmark logs.

## Speed claims
None (benchmarks are mostly scores).

## Techniques
1. **Optuna pruning HPO** (`exp_manager.py`): TPE (multivariate, n_startup_trials), Random, AutoSampler; Median (n_warmup_steps=n_evaluations//3) / SuccessiveHalving (reduction 4). `TrialEvalCallback` does periodic evaluation with report/should_prune.
2. **Reparameterized search space** (`hyperparams_opt.py`): 1-γ and 1-λ in log scale, n_steps and batch_size as 2^k.
3. **Parallel trials + journal storage**: one `JournalFileBackend` file shared across multiple processes, `max_total_trials`.
4. **Vector environment selection**: Dummy by default (Subproc mostly gives no gain and uses too much memory, code comment).
5. **Collection and training in parallel threads** (`ParallelTrainCallback`, SAC/TQC).
6. **Thread count control** (`--num-threads`).
7. **VecNormalize statistics saving**.

## Use in training
HPO uses pruning + log reparameterization + journal distribution. Lightweight environments are vectorized in a single process. Off-policy overlaps collection and updates. Concurrent CPU experiments limit threads.

## Sources
- https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/exp_manager.py
- https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/callbacks.py
- https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/hyperparams_opt.py
- https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/train.py
