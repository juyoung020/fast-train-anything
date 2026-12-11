# 하드웨어 가속기 집합(CPU/GPU/NPU)만 지정하면 런타임이 위임·디스패치 자동 선택 (`backend-partition-delegation`)

- 분류: `algo-selection`
- 병목: `compute-bound`, `developer-time`, `postprocessing-cost`
- 사용 저장소: 3개

다른 이름: NPU가 못 하는 연산은 ONNX Runtime CPU 작업으로 넘기는 이종 작업 그래프(useORT) / 연산자 지원 검사(dtype·제약)로 부분그래프를 가속기 백엔드에 위임, 나머지는 이식형 커널 / 하드웨어 가속기 집합(CPU/GPU/NPU)만 지정하면 런타임이 위임·디스패치 자동 선택

## 사례

### [DEEPX-AI/dx_rt](../../analyses/DEEPX-AI__dx_rt.md)

- 근거: [lib/include/dxrt/inference_option.h · InferenceOption::useORT](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_option.h)
- 학습에 쓰는 법: NPU 미지원 후처리를 CPU 작업으로 자동 분리하되, 시간 분해로 CPU 몫을 확인
- 함정: CPU 작업이 끼면 NPU↔CPU 왕복 — 끄면 NPU 부분만 실행되므로 후처리를 직접 구현해야 함

```
/** if this is true, all task will works. if false, only npu task works. */
bool useORT = ORT_OPTION_DEFAULT;
```

### [google-ai-edge/LiteRT](../../analyses/google-ai-edge__LiteRT.md)

- 근거: [litert/runtime/compiled_model.cc · LiteRtCompiledModelT::InitializeModel](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/compiled_model.cc), [litert/runtime/dispatch/dispatch_delegate.cc · dispatch delegate](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/dispatch/dispatch_delegate.cc)
- 학습에 쓰는 법: 배포 정책은 가속기 집합만 지정하고 실패 시 CPU 폴백을 런타임에 맡긴다

```
if (hw_accelerators & (kLiteRtHwAcceleratorNpu | kLiteRtHwAcceleratorGpu)) {
  litert::internal::KeepModelBufferReadOnlyUntilWritten(...);
```

### [pytorch/executorch](../../analyses/pytorch__executorch.md)

- 근거: [backends/xnnpack/partition/xnnpack_partitioner.py · XnnpackOperatorSupport.is_node_supported](https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/backends/xnnpack/partition/xnnpack_partitioner.py)
- 학습에 쓰는 법: 정책 그래프 중 가속기 지원 연산만 묶어 넘기고 경계 수를 세서 분할 품질 확인
- 함정: 부분그래프 경계마다 백엔드 전환 비용 — 작은 조각이 많으면 오히려 느림

```
def is_node_supported(self, submodules, node: torch.fx.Node) -> bool:
    ... check_common_constraints(node) / _constraint(target) 별 함수(mean_dim, maxpool2d_with_indices, quant_per_channel_default ...)
```

