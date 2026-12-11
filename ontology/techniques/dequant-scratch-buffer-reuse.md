# 4비트 가중치 역양자화를 장치별 전역 버퍼 하나에 덮어쓰기 (`dequant-scratch-buffer-reuse`)

- 분류: `memory-saving`
- 병목: `launch-overhead`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- 근거: [unsloth/kernels/utils.py · fast_dequantize (WEIGHT_BUFFERS)](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/utils.py)
- 학습에 쓰는 법: QLoRA 에서 층마다 bf16 가중치 텐서를 새로 할당하지 않고 최대 크기 버퍼 하나를 재사용
- 함정: 기본 스트림 전용, 다른 스트림·컴파일 중에는 전역 버퍼를 쓰면 경쟁 상태

```
if WEIGHT_BUFFER is None or WEIGHT_BUFFER.dtype != dtype:
    WEIGHT_BUFFERS[device_index] = WEIGHT_BUFFER = torch_empty(size, ...)
if size > WEIGHT_BUFFER.numel():
    WEIGHT_BUFFER.resize_(size)
out = WEIGHT_BUFFER[:size].view(shape)
```

