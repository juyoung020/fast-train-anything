# Maintain poly (1/t family) and EMA weight averages as separate state_dicts during training (`online-weight-averaging`)

- Category: `optimizer-design`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Maintain poly (1/t family) and EMA weight averages as a separate state_dict during training

## Cases

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- Evidence: [open_lm/utils/averaging_utils.py · Averager.update](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/utils/averaging_utils.py)
- Use in training: Get a good checkpoint from averaged weights even without lr decay - an external-averaging version of Schedule-Free.
- Pitfalls: Extra memory for the averaged model (one more copy of the parameters)

```
# poly: av.add_(model_sd[k] - av, alpha=(eta + 1) / (eta + t))
av_sd[av_sd_k].mul_(self.gamma).add_(model_sd[k], alpha=1 - self.gamma)
```

