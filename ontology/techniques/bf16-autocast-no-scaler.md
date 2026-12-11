# bf16 지원 GPU면 autocast(bf16) — GradScaler 불필요, fp16일 때만 GradScaler. TF32 matmul/cudnn 허용 (`bf16-autocast-no-scaler`)

- 분류: `low-precision-training`
- 병목: `communication`, `compute-bound`, `memory-bandwidth`, `tensor-core-underuse`
- 사용 저장소: 4개

다른 이름: bf16 autocast (지수 범위가 FP32와 같아 grad scaler 불필요), fp16 거부 / bf16 가능하면 bf16, 아니면 fp16 으로 FSDP MixedPrecision / bf16 계산·통신 + fp32 마스터 가중치(혼합 정밀도) / bf16 지원 GPU면 autocast(bf16) — GradScaler 불필요, fp16일 때만 GradScaler. TF32 matmul/cudnn 허용

## 사례

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- 근거: [train.py · dtype / ctx = torch.amp.autocast / allow_tf32 / GradScaler(enabled=(dtype == 'float16'))](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py)
- 학습에 쓰는 법: 기본 정밀도 설정.

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- 근거: [training/3b_fine_web_edu.py · amp_dtype = torch.bfloat16 if bf16_ok else torch.float16; MixedPrecision](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/training/3b_fine_web_edu.py)
- 학습에 쓰는 법: 대형 정책·월드모델 학습에서 bf16 혼합정밀로 메모리·대역폭을 절반으로.

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · main (PROF_AMP, _amp_dtype)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: 정책·가치망 학습을 bf16 autocast 로, loss scaling 코드 없이.
- 함정: forward-mode AD(Sobolev 항)는 autocast 를 건너뛰므로 그 구간은 autocast(enabled=False)로 fp32 실행.

```
# bf16 only: fp16 would need a gradient scaler, bf16 has the exponent range of fp32
with torch.autocast("cuda", dtype=_amp_dtype, enabled=_amp_dtype is not None):
```

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- 근거: [tests/adapters.py · get_fsdp compute_dtype](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py), [https://huggingface.co/docs/transformers/main/en/perf_train_gpu_one · bf16 ... You can use bf16 without adding any loss scaling](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/https://huggingface.co/docs/transformers/main/en/perf_train_gpu_one), [https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html · Use mixed precision and AMP — up to 3x overall speedup](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- 효과: claim: AMP 최대 3배(Volta 이후); source: https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html; conditions: PyTorch 튜닝 가이드 주장
- 학습에 쓰는 법: RL 정책·가치망 학습 기본 정밀도 bf16 + fp32 마스터
- 함정: fp16은 손실 스케일링 필요, bf16은 불필요(Ampere 이후)

