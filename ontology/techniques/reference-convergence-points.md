# Judge normal range of submission convergence speed from multi-seed reference convergence point (RCP) logs per batch size (`reference-convergence-points`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `sample-efficiency`
- Repositories: 1

Also known as: Judge the normal range of a submission's convergence speed with per-batch-size multi-seed reference convergence point (RCP) logs

## Cases

### [mlcommons/training](../../analyses/mlcommons__training.md)

- Evidence: [recommendation/rcp_logs/gbs_8192/ · seed*.log](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/recommendation/rcp_logs/gbs_8192/), [llm_moe_pretraining/nemo/rcp_logs/15360/ · seed_1.out .. seed_6.out](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/llm_moe_pretraining/nemo/rcp_logs/15360/), [https://github.com/mlcommons/training_policies · RCP rules (training_rules)](https://github.com/mlcommons/training_policies)
- Use in training: When introducing a new training setup, first check that it falls within the convergence-curve distribution of 5-10 seeds of the reference setup
- Pitfalls: Converging abnormally faster than the reference (lucky seed, validation leak) is subject to normalization or rejection
- Pitfalls: Seed variance is large, so no conclusion from a single run

