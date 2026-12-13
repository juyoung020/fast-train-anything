# Combination of intra-node expert parallelism + memory-efficient PP schedule + FP8 mixed precision + fine-grained recomputation (`intranode-ep-fp8-finegrained-recompute`)

- Category: `low-precision-training`
- Bottleneck: `activation-memory`, `communication`
- Repositories: 1

Also known as: A combination of intra-node expert parallelism + memory-efficient PP schedule + FP8 mixed precision + fine-grained recomputation

## Cases

### [ref/baidu](../../analyses/ref__baidu.md)

- Evidence: [https://github.com/PaddlePaddle/ERNIE · Scaling-Efficient Infrastructure](https://github.com/PaddlePaddle/ERNIE)
- Effect: claim: ERNIE 4.5 largest pretraining MFU 47%; source: https://github.com/PaddlePaddle/ERNIE; conditions: 424B family
- Use in training: Confine EP within NVLink to limit all-to-all cost.
- Pitfalls: README-level evidence - detailed figures are in the technical report

