# LoRA+: B matrix (and 1D params) get lr_ratio times larger learning rate than A (`loraplus-separate-lr`)

- Category: `optimizer-design`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: LoRA+ uses a learning rate lr_ratio times larger for B matrices (and 1D params) than A

## Cases

### [hiyouga/LlamaFactory](../../analyses/hiyouga__LlamaFactory.md)

- Evidence: [src/llamafactory/train/trainer_utils.py · _create_loraplus_optimizer](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/trainer_utils.py)
- Use in training: Faster LoRA convergence for the same step count
- Pitfalls: Embedding LoRA B has a separate learning rate

```
loraplus_lr = training_args.learning_rate * finetuning_args.loraplus_lr_ratio
elif "lora_B" in name or param.ndim == 1:
    param_dict["lora_b"].append(param)
```

