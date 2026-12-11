# LoRA MLP/QKV 블록 순·역전파를 손으로 유도한 autograd.Function 하나로 융합 (`fused-lora-autograd`)

- 분류: `kernel-fusion`
- 병목: `activation-memory`, `memory-roundtrip`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- 근거: [unsloth/kernels/fast_lora.py · LoRA_MLP](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/fast_lora.py), [unsloth/kernels/fast_lora.py · LoRA_QKV](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/fast_lora.py), [unsloth/kernels/utils.py · matmul_lora](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/utils.py)
- 학습에 쓰는 법: 어댑터 학습에서 X@A 를 Q/K/V 가 공유(_shared_XA)하고 기울기를 addmm_ 로 제자리 누적해 중간 텐서를 만들지 않는다
- 함정: dropout·lora_bias·DoRA·DTensor·forward-mode AD 가 있으면 융합 경로를 끄고 기본 순서로 돌아감(_needs_peft_forward, lora_first 조건)
- 함정: gfx12 bf16 GEMM 은 내부 차원이 64 배수가 아니면 범위 밖 읽기(_tokens_addmm_ 꼬리 패딩)

```
### Down projection LoRA weights
dC/dAw =       h.T @ dY @ B.T
dC/dBw = A.T @ h.T @ dY
### Gate projection LoRA weights
dC/dAg =       X.T @ (D @ W.T * df * g) @ B.T
dC/dBg = A.T @ X.T @ (D @ W.T * df * g)
```

