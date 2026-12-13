# Log INIT_START, RUN_START, EVAL_ACCURACY, RUN_STOP as standard keys with samples_count (`structured-run-event-log`)

- Category: `measurement`
- Bottleneck: `developer-time`, `measurement-error`
- Repositories: 1

Also known as: Record INIT_START, RUN_START, EVAL_ACCURACY and RUN_STOP with samples_count under standard keys

## Cases

### [mlcommons/training](../../analyses/mlcommons__training.md)

- Evidence: [llama2_70b_lora/scripts/mlperf_logging_utils.py · LoraLogger.start, LoraLogger.end, LoraLogger.event](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/llama2_70b_lora/scripts/mlperf_logging_utils.py)
- Use in training: Leaving training logs as standard events makes time decomposition across runs (init, train, eval) and automatic checks easy
- Pitfalls: Initialization (model load, compile) is split into an INIT section and excluded from RUN time - the allowed scope per the rules must be checked

