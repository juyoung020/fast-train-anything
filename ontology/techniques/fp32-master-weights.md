# 정방향은 BF16 파라미터, 갱신은 FP32 마스터 사본(샤드만)에서 하고 결과를 BF16로 내려 씀 (`fp32-master-weights`)

- 분류: `low-precision-training`
- 병목: `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [train_gpt2.cu · gpt2_allocate_state (master_weights, shard_num_parameters)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu), [llmc/adamw.cuh · adamw_update (master_params_memory)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/adamw.cuh)
- 학습에 쓰는 법: BF16 학습의 기본 레시피. 옵티마이저 상태·마스터는 FP32, 계산 텐서는 BF16.
- 함정: 마스터는 ZeRO 샤드 크기로만 잡아 메모리를 아낀다.

