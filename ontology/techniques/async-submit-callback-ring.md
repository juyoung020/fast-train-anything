# Submit inputs continuously with RunAsync, receive completions via callback; bufferCount buffers set the in-flight depth (pipeline depth) (`async-submit-callback-ring`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `host-sync`, `latency-bound`
- Repositories: 1

Also known as: Submit inputs continuously with RunAsync and receive completion via callback - bufferCount buffers set in-flight jobs (pipeline depth)

## Cases

### [DEEPX-AI/dx_rt](../../analyses/DEEPX-AI__dx_rt.md)

- Evidence: [lib/include/dxrt/inference_engine.h · InferenceEngine::RunAsync / RegisterCallback / Wait](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_engine.h), [lib/include/dxrt/inference_option.h · InferenceOption::bufferCount](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_option.h), [examples/cpp/run_async_model_bufcount/run_async_model_bufcount.cpp · main](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/examples/cpp/run_async_model_bufcount/run_async_model_bufcount.cpp)
- Use in training: Switch on-board policy inference to async submit + callbacks to overlap preprocessing, transfer and NPU execution
- Pitfalls: Heavy postprocessing inside the callback blocks the completion thread and idles the NPU - move postprocessing to a separate queue
- Pitfalls: Too few buffers and PCIe transfer does not overlap with NPU execution

```
option_1.bufferCount = 6; // set buffer count to 6
ie_1.RegisterCallback([&](TensorPtrs& outputs, void* userArg) { callback_count_1++; ... });
for (...) {
    // inference asynchronously, use all npu cores
    ie_1.RunAsync(inputPtr_1.data(), nullptr);
}
```

