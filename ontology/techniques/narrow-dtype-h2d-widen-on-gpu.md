# input_ids 를 좁은 정수형으로 보내고 GPU 에서 int64 로 변환 — PCIe 전송량 축소 (`narrow-dtype-h2d-widen-on-gpu`)

- 분류: `preprocessing-reduction`
- 병목: `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DeepSpec](../../analyses/deepseek-ai__DeepSpec.md)

- 근거: [deepspec/data/cuda_prefetcher.py · move_batch_to_device](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/data/cuda_prefetcher.py)
- 학습에 쓰는 법: 관측·인덱스는 최소 정밀도로 전송하고 장치에서 넓힌다.

