# logsumexp² 항(z-loss, 1e-4)으로 출력 로짓 크기 억제 (`z-loss-logit-regularization`)

- 분류: `low-precision-training`
- 병목: `numerical-drift`
- 사용 저장소: 1개

## 사례

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- 근거: [open_lm/losses.py · CrossEntropyLossWithZLoss.forward](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/losses.py)
- 학습에 쓰는 법: bf16 학습에서 소프트맥스 로짓 폭주·손실 스파이크를 줄여 높은 lr 을 허용.

```
return super().forward(input, target) + self.eps * torch.square(torch.logsumexp(input, dim=-1)).mean()
```

