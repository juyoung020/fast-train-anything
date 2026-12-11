# LoRA+ — B 행렬(와 1차원 파라미터)에 A 보다 lr_ratio 배 큰 학습률 (`loraplus-separate-lr`)

- 분류: `optimizer-design`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [hiyouga/LlamaFactory](../../analyses/hiyouga__LlamaFactory.md)

- 근거: [src/llamafactory/train/trainer_utils.py · _create_loraplus_optimizer](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/trainer_utils.py)
- 학습에 쓰는 법: 같은 스텝 수에서 LoRA 수렴을 빠르게 한다
- 함정: 임베딩 LoRA B 는 별도 학습률

```
loraplus_lr = training_args.learning_rate * finetuning_args.loraplus_lr_ratio
elif "lora_B" in name or param.ndim == 1:
    param_dict["lora_b"].append(param)
```

