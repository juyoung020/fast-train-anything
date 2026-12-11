# 백엔드 버퍼 요구조건(크기·정렬·버퍼 종류)을 질의해 맞는 사용자 버퍼는 직접 등록, 안 맞으면만 CPU 복사 (`buffer-requirements-zero-copy`)

- 분류: `gpu-residency`
- 병목: `memory-roundtrip`, `pcie-transfer`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [google-ai-edge/LiteRT](../../analyses/google-ai-edge__LiteRT.md)

- 근거: [litert/runtime/compiled_model.cc · can_register_with_backend / RegisterTensorBuffer](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/compiled_model.cc), [litert/cc/litert_compiled_model.h · GetInputBufferRequirements / CreateInputBuffers](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/cc/litert_compiled_model.h)
- 학습에 쓰는 법: 카메라·시뮬 출력 버퍼를 추론 백엔드 요구 형식(AHWB·GL·OpenCL·Metal 버퍼)으로 처음부터 할당해 전처리 복사 제거
- 함정: 정렬이 안 맞거나 작으면 조용히 CPU 경로(복사)로 떨어짐 — CreateInputBuffers로 백엔드가 원하는 버퍼를 받아 쓰는 게 안전

```
if (reqs->BufferSize() > 0 && buffer->buffer_size() < reqs->BufferSize()) return false;
if (reinterpret_cast<uintptr_t>(host_mem_addr) % reqs->Alignment() != 0) return false;
...
buffer_context_->RegisterTensorBuffer(tensor, std::move(duplicated_buffer));
tensor->allocation_type = kTfLiteNonCpu;   // TFLite가 따로 할당하지 않게
tensor->data.data = nullptr;
```

