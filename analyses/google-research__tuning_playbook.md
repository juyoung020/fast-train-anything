# google-research/tuning_playbook

## Overview
The "Deep Learning Tuning Playbook" by authors from Google Brain and Harvard. A single README.md file (about 2,150 lines), no code. The parts directly tied to training speed are batch-size selection, deciding the number of steps, short→long round tuning, input pipeline, periodic evaluation, checkpoints, and remedies for instability.

## Speed claims
No numbers. The core claim is the diagnostic rule "before the accelerator saturates, doubling the batch should double throughput, otherwise it is an IO or synchronization bottleneck".

## Techniques
### 1. Throughput-proportional batch selection (throughput-scaling-batch-size-selection)
```
time per step = (batch size) / (training throughput)
training time = (time per step) x (total number of steps)
```
- Run a few steps with power-of-two batches to measure the memory limit and throughput.
- Increase the batch only up to the range where step time stays constant regardless of batch → beyond that is a bottleneck (gpu-idle signal).
- Up to the critical batch, doubling the batch = halving the steps (perfect scaling). The batch that minimizes training time = the largest batch at which the step count still decreases.
- Avoid gradient accumulation since it has no throughput gain (anti-pattern).

### 2. Quasi-random exploration (quasi-random-exploration-search)
Because the purpose of the exploration phase is insight, use non-adaptive low-discrepancy search: easy parallel launches, tolerance of failed trials, post-hoc reanalysis and redefinition of the search space. BO only in the exploitation phase.

### 3. max_train_steps from an lr sweep (lr-sweep-max-steps-estimate)
Constant-lr grid → the step count of the trial that fit the training set perfectly fastest = initial N.

### 4. Increasing steps per round (multi-round-increasing-step-tuning)
Under compute constraints, round 1 = trials about 10% shorter than the real length for model and optimizer hyperparameters, round 2 = only a few good points at the real length. lr-decay-type hyperparameters transfer poorly because of short-horizon bias.

### 5. Reducing periodic evaluation (sampled-periodic-eval-set): shrinking post-processing
- Evaluate at step intervals (not time intervals).
- Evaluation batch ≥ training batch (no activations are stored, so memory per example is smaller).
- Use an unbiased sample instead of the whole offline evaluation set; check there is no skew against the full set, and beware of overfitting from repeated use.

### 6. Retrospective best checkpoint (retrospective-best-checkpoint)
Run to the fixed final step while keeping the best N, then choose after the end. No active early stopping is needed.

### 7. Input pipeline checklist (input-pipeline-profile-checklist): shrinking preprocessing and removing synchronization
Asynchronous data IO, expensive online preprocessing (move it offline once), **device→host metric synchronization is a hidden barrier that blocks prefetch**, early removal of unused features, prefetch, replicating generation jobs (tf.data service).

### 8. Instability remedy ladder (instability-fix-ladder)
If the optimal lr sticks to the edge of the feasible range, suspect instability → confirm the loss spike with a 5~10x lr → warmup (early instability) → gradient clipping → change the optimizer → pre-norm (x + f(Norm(x))) and zero-initialized residuals → lower lr last. The priority is to keep training fast by letting it tolerate a larger lr.

## Use in training
- Treat the number of envs and rollout length as the batch, and look for the synchronization bottleneck first at the point where SPS stops scaling proportionally.
- Filter hours-long RL trials with short rounds and run only the final candidates long.
- Validation matches use fixed samples and step intervals, with post-hoc selection of the best N checkpoints.
- Check whether host synchronizations such as loss.item() and print in the loop break prefetch and asynchronous execution.

## Sources
- https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md
