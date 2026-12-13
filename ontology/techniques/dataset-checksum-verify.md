# Verify input identity with md5/sha256 checksums after dataset download (`dataset-checksum-verify`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

## Cases

### [mlcommons/training](../../analyses/mlcommons__training.md)

- Evidence: [recommendation/verify_dataset.sh · checksum file comparison](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/recommendation/verify_dataset.sh), [recommendation/md5sums_yambda_5b_processed.txt · md5 list](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/recommendation/md5sums_yambda_5b_processed.txt)
- Use in training: Before speed-comparison experiments, check by hash that the input data and initial-condition files are the same

