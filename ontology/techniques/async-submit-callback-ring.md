# RunAsync로 입력을 연속 제출하고 완료는 콜백으로 받음 — bufferCount 개 버퍼가 진행 중 작업 수(파이프라인 깊이)를 정함 (`async-submit-callback-ring`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `host-sync`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [DEEPX-AI/dx_rt](../../analyses/DEEPX-AI__dx_rt.md)

- 근거: [lib/include/dxrt/inference_engine.h · InferenceEngine::RunAsync / RegisterCallback / Wait](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_engine.h), [lib/include/dxrt/inference_option.h · InferenceOption::bufferCount](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_option.h), [examples/cpp/run_async_model_bufcount/run_async_model_bufcount.cpp · main](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/examples/cpp/run_async_model_bufcount/run_async_model_bufcount.cpp)
- 학습에 쓰는 법: 보드 위 정책 추론을 비동기 제출 + 콜백으로 바꿔 전처리·전송·NPU 실행을 겹친다
- 함정: 콜백 안에서 무거운 후처리를 하면 완료 스레드가 막혀 NPU가 다시 놂 — 후처리는 별도 큐로
- 함정: 버퍼 수가 너무 적으면 PCIe 전송과 NPU 실행이 겹치지 않음

```
option_1.bufferCount = 6; // set buffer count to 6
ie_1.RegisterCallback([&](TensorPtrs& outputs, void* userArg) { callback_count_1++; ... });
for (...) {
    // inference asynchronously, use all npu cores
    ie_1.RunAsync(inputPtr_1.data(), nullptr);
}
```

