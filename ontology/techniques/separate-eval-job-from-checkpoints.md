# Eval inside the training job (EveryNSteps) or as a separate job (StandaloneEveryCheckpoint: on every new checkpoint) (`separate-eval-job-from-checkpoints`)

- Category: `postprocessing-reduction`
- Bottleneck: `gpu-idle`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Evaluation inside the training job (EveryNSteps) or a separate job (StandaloneEveryCheckpoint: per new checkpoint, skipping intermediates if slow); multiple evals in one job via job_group

## Cases

### [google-research/kauldron](../../analyses/google-research__kauldron.md)

- Evidence: [kauldron/evals/run_strategies.py · StandaloneEveryCheckpoint, job_group](https://github.com/google-research/kauldron/blob/b3b376acd02fce0270d53237e071e1cf65bf1d5a/kauldron/evals/run_strategies.py)
- Use in training: Evaluation does not stall training accelerators

