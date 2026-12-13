# Query backend buffer requirements (size, alignment, buffer kind); register matching user buffers directly, CPU copy only otherwise (`buffer-requirements-zero-copy`)

- Category: `gpu-residency`
- Bottleneck: `memory-roundtrip`, `pcie-transfer`, `preprocessing-cost`
- Repositories: 1

Also known as: Query backend buffer requirements (size, alignment, buffer type) and register matching user buffers directly, CPU copy only on mismatch

## Cases

### [google-ai-edge/LiteRT](../../analyses/google-ai-edge__LiteRT.md)

- Evidence: [litert/runtime/compiled_model.cc · can_register_with_backend / RegisterTensorBuffer](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/compiled_model.cc), [litert/cc/litert_compiled_model.h · GetInputBufferRequirements / CreateInputBuffers](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/cc/litert_compiled_model.h)
- Use in training: Allocate camera/sim output buffers in the inference backend's required format (AHWB, GL, OpenCL, Metal buffers) from the start to remove preprocessing copies
- Pitfalls: Misaligned or undersized buffers silently fall back to the CPU (copy) path; safer to get backend-preferred buffers via CreateInputBuffers

```
if (reqs->BufferSize() > 0 && buffer->buffer_size() < reqs->BufferSize()) return false;
if (reinterpret_cast<uintptr_t>(host_mem_addr) % reqs->Alignment() != 0) return false;
...
buffer_context_->RegisterTensorBuffer(tensor, std::move(duplicated_buffer));
tensor->allocation_type = kTfLiteNonCpu;   // so TFLite does not allocate separately
tensor->data.data = nullptr;
```

