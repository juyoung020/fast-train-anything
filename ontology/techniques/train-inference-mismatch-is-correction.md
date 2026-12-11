# 롤아웃 엔진과 학습 엔진의 로그확률 차이를 절단·마스크 중요도 비율로 보정(TIS/MIS) (`train-inference-mismatch-is-correction`)

- 분류: `training-loop`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [trl/trainer/grpo_trainer.py · vllm_importance_sampling_mode (token_truncate, token_mask, sequence_truncate, sequence_mask)](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/grpo_trainer.py)
- 학습에 쓰는 법: 롤아웃을 빠른 엔진(양자화·다른 커널)으로 돌려도 편향을 억제한다
- 함정: 빠른 추론 커널(다른 정밀도·배치 불변성 없음)을 쓰면 같은 가중치라도 로그확률이 달라 사실상 오프폴리시

```
invalid_mis_mask = (raw_vllm_importance_sampling_ratio < min_val) | (raw_vllm_importance_sampling_ratio > max_val)
if self.vllm_importance_sampling_mode in ["sequence_truncate", "token_truncate"]:
    vllm_importance_sampling_ratio = torch.clamp(raw_..., min=clip_min, max=clip_max)
elif self.vllm_importance_sampling_mode in ["sequence_mask", "token_mask"]:
    vllm_importance_sampling_ratio = raw_....masked_fill(invalid_mis_mask, value=0.0)
```

