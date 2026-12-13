# facebook/Ax

## Overview
An adaptive experimentation platform on top of BoTorch. Devices that reduce both "number of trials × length of trials" in HPO: automatic selection of generation strategy (Sobol→GP BO), learning-curve early-stopping strategies, checking the safety of early stopping by replaying past experiments, and transfer learning across experiments.

## Speed claims
None.

## Techniques
1. **Initial design rule (space-filling-initial-design)**: `max(min(2·d, N//5), 5)` Sobol points, then a BoTorch GP.
2. **Percentile early stopping (learning-curve-percentile-early-stopping)**: percentile_threshold (50), min_progression (10), min_curves (5), patience, normalize_progressions. The stability-gated version protects the top and stops only flat curves.
3. **Replay audit (early-stopping-replay-audit)**: past experiments are replayed with replay_experiment to estimate whether best_trial_vulnerable and the savings, used directly to protect late-blooming trials.
4. **Transfer learning (warm-start-hpo-from-previous-trials)**: TransferLearningAdapter.

## Use in training
To avoid killing late-blooming RL policies with early stopping, run a replay audit on past training logs before enabling it and choose the threshold.

## Sources
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/generation_strategy/dispatch_utils.py
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/strategies/percentile.py
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/strategies/stability_gated.py
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/experiment_replay.py
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/simulation.py
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/adapter/transfer_learning/adapter.py
