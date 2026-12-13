# Suppress output logit magnitude with a logsumexp² term (z-loss, 1e-4) (`z-loss-logit-regularization`)

- Category: `low-precision-training`
- Bottleneck: `numerical-drift`
- Repositories: 1

## Cases

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- Evidence: [open_lm/losses.py · CrossEntropyLossWithZLoss.forward](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/losses.py)
- Use in training: In bf16 training, reduce softmax-logit blow-up and loss spikes to allow a higher lr.

```
return super().forward(input, target) + self.eps * torch.square(torch.logsumexp(input, dim=-1)).mean()
```

