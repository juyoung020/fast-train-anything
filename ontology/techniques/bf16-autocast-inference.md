# CUDA 에서만 bf16 autocast 추론, CPU 는 명시적 무효 (`bf16-autocast-inference`)

- 분류: `low-precision-training`
- 병목: `compute-bound`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/physicsnemo-cfd](../../analyses/NVIDIA__physicsnemo-cfd.md)

- 근거: [physicsnemo/cfd/evaluation/models/inference_autocast.py · cuda_bf16_autocast](https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/evaluation/models/inference_autocast.py)
- 학습에 쓰는 법: 대리모델 추론(롤아웃 중 호출)을 bf16 autocast 로 감싸 GPU 처리량을 높인다.
- 함정: device_type='cuda' 를 강제하지 않도록 CPU 경로를 분리

```
with torch.autocast(device_type=device_type, enabled=use_cuda, dtype=torch.bfloat16):
    yield
```

