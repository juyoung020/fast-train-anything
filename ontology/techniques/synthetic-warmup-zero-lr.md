# 측정 전 가짜 배치·lr 0·beta 1로 학습 스텝을 돌려 커널 선택·그래프 캡처·할당을 끝내고 상태 복원 (`synthetic-warmup-zero-lr`)

- 분류: `launch-sync`
- 병목: `gpu-idle`, `launch-overhead`, `measurement-error`, `recompilation`
- 사용 저장소: 1개

## 사례

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- 근거: [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_warmup.py · create_synthetic_batch, WarmupCallback.on_data_init_start](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_warmup.py)
- 학습에 쓰는 법: RL 학습 시작 전 가짜 롤아웃·업데이트로 torch.compile·CUDA Graph·cuBLAS 선택을 끝내고 옵티마이저·스케줄러를 원상복구
- 함정: lr 0이어도 Adam 모멘트가 바뀌므로 beta=1, bias_correction 끔으로 상태를 보존
- 함정: 검증 경로도 따로 워밍업(WARMUP_VALIDATION_STEPS=5)

```
group["betas"] = [1.0, 1.0]; group["bias_correction"] = False
group["lr"] = 0.0; group["weight_decay"] = 0.0
scheduler_state = context.scheduler.state_dict()
for step_idx in range(self.train_steps): train_module.train_step(...)
context.scheduler.load_state_dict(scheduler_state)   # 워밍업이 바꾼 상태 복원
```

