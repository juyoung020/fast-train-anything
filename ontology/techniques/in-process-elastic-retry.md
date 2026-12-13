# When Pathways reports a slice failure, catch it in the same Python process and restore the last committed checkpoint, skipping XLA recompilation (`in-process-elastic-retry`)

- Category: `training-loop`
- Bottleneck: `gpu-idle`, `recompilation`
- Repositories: 1

Also known as: When Pathways reports a slice failure, catch the exception in the same Python process and recover from the last committed checkpoint -> skip XLA recompilation

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/run_maxtext/run_maxtext_elastic_training.md · elastic_retry](https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/run_maxtext/run_maxtext_elastic_training.md)
- Use in training: Save compile time on failure recovery

