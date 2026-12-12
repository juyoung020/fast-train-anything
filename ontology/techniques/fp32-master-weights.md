# FP32GradientAccumulator — FP32 가중치 사본과 FP32 기울기를 하나의 큰 평탄 버퍼 view로 두고 (`fp32-master-weights`)

- 분류: `low-precision-training`
- 병목: `communication`, `numerical-drift`
- 사용 저장소: 2개

다른 이름: FP32GradientAccumulator — FP32 가중치 사본과 FP32 기울기를 하나의 큰 평탄 버퍼 view로 두고, 누적 스텝엔 reduce 없이 FP32로 더함 / 정방향은 BF16 파라미터, 갱신은 FP32 마스터 사본(샤드만)에서 하고 결과를 BF16로 내려 씀

## 사례

### [huggingface/nanotron](../../analyses/huggingface__nanotron.md)

- 근거: [src/nanotron/optim/gradient_accumulator.py · FP32GradientAccumulator (build_grad_buffers, _contiguous_fp32_grad_buffer, big_flat_buffer)](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/optim/gradient_accumulator.py)
- 학습에 쓰는 법: BF16 모델 + 긴 기울기 누적에서 정밀도 손실 없이, 통신은 마지막 누적에만.
- 함정: FP32 사본을 생성자에서 만들므로 파라미터 로드 후 생성해야 한다(주석).

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [train_gpt2.cu · gpt2_allocate_state (master_weights, shard_num_parameters)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu), [llmc/adamw.cuh · adamw_update (master_params_memory)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/adamw.cuh)
- 학습에 쓰는 법: BF16 학습의 기본 레시피. 옵티마이저 상태·마스터는 FP32, 계산 텐서는 BF16.
- 함정: 마스터는 ZeRO 샤드 크기로만 잡아 메모리를 아낀다.

