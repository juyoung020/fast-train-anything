# log_softmax→gather 를 행 루프·logsumexp 로 바꿔 피크 메모리 축소 (`selective-log-softmax-loop`)

- 분류: `memory-saving`
- 병목: `activation-memory`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [trl/trainer/utils.py · selective_log_softmax](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/utils.py)
- 학습에 쓰는 법: 정책 로그확률 계산 시 [B,T,V] log_softmax 텐서를 통째로 만들지 않는다
- 함정: bf16 에서 logsumexp 방식은 불안정 → 행별 log_softmax 로 폴백

```
selected_logits = torch.gather(logits, dim=-1, index=index)
# loop to reduce peak mem consumption
logsumexp_values = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
per_token_logps = selected_logits - logsumexp_values.unsqueeze(-1)
```

