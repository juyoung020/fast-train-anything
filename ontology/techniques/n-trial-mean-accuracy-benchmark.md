# Claim target accuracy as the mean over n=200 runs; save the full code with logs (`n-trial-mean-accuracy-benchmark`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Target accuracy claimed as the mean over n=200 runs; full code saved with logs

## Cases

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- Evidence: [airbench94_muon.py · __main__ (torch.save(dict(code=code, accs=accs)))](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- Use in training: Judge speed recipes by 'time to reach the same mean target' (multiple seeds for RL).
- Pitfalls: single-run accuracy variance is too high for 0.1 pp comparisons — use mean and std

