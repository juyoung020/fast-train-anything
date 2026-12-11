# LoRA 파라미터·기울기만 FP32, GEMM 입력은 BF16 이고 출력만 FP32(전체 FP32 활성 복사 없음) (`fp32-lora-grad-bf16-gemm`)

- 분류: `low-precision-training`
- 병목: `memory-capacity`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [axolotl-ai-cloud/axolotl](../../analyses/axolotl-ai-cloud__axolotl.md)

- 근거: [docs/lora_optims.qmd · FP32 LoRA gradients (lora_fp32_gradients)](https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/docs/lora_optims.qmd)
- 학습에 쓰는 법: 긴 누적에서 bf16 반올림 오차를 줄이되 메모리는 작은 어댑터 분량만 늘린다
- 함정: 저랭크 중간값·활성 미분은 계산 dtype 이라 융합/비융합이 비트 동일하지 않음
- 함정: FSDP2 는 reduce_dtype float32, DeepSpeed 는 grad_accum_dtype fp32 로 맞춰야 함

