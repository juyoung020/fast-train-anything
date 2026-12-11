# 배치 크기를 미리 정한 버킷으로 패딩해 버킷별 CUDA Graph 재생(FULL/PIECEWISE) (`padded-shape-bucket-cudagraph`)

- 분류: `launch-sync`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 4개

다른 이름: RewriteCUDAGraph 로 정적 부분을 그래프로 묶고 심볼릭 캡처 힌트로 형태별 그래프 / 디코드 배치 크기 버킷별 CUDA Graph / 배치 크기 간격별로 CUDA Graph 를 캡처(패딩 시퀀스로 채움), 샘플링·검증도 그래프 안에 넣고 고정 핀 호스트 버퍼로 입출력 / 배치 크기를 미리 정한 버킷으로 패딩해 버킷별 CUDA Graph 재생(FULL/PIECEWISE)

## 사례

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- 근거: [deepinfer/worker/cuda_graph_runner.py · build_graph_batch_sizes, CudaGraphRunner.capture](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/worker/cuda_graph_runner.py), [deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py · MappedHostMemoryTensor](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py)
- 학습에 쓰는 법: 작은 고정 모양 스텝(디코드·정책 추론)은 그래프 캡처 + 핀 메모리 직접 쓰기로 D2H 복사도 없앤다.
- 함정: 핀 호스트 메모리를 커널이 직접 쓸 때 원 버퍼는 그래프 완료까지 살아 있어야 하고 CPU 는 완료 이벤트 후 읽기.

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- 근거: [python/mlc_llm/compiler_pass/pipeline.py · RewriteCUDAGraph, AttachCUDAGraphSymbolicCaptureHints, AttachCUDAGraphAllocInitFunc](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/pipeline.py)
- 학습에 쓰는 법: 컴파일러가 그래프 가능 구간을 자동으로 찾아 묶는다

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py · DecodeCudaGraphRunner](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py)
- 학습에 쓰는 법: 디코드 루프 런치 비용 제거

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [vllm/compilation/cuda_graph.py · CUDAGraphWrapper.__call__](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/compilation/cuda_graph.py), [vllm/compilation/piecewise_backend.py · PiecewiseBackend](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/compilation/piecewise_backend.py)
- 학습에 쓰는 법: 디코드 스텝처럼 작은 커널이 수백 개인 루프는 배치 크기 버킷별 그래프로 런치 비용을 없앤다(RL 환경 스텝 루프에도 동일)
- 함정: 패딩 토큰 수를 CUDAGraphStat 로 따로 집계 — 버킷 간격이 넓으면 패딩 낭비가 커진다
- 함정: attention 처럼 형태가 자주 바뀌는 부분은 그래프에서 빼고(PIECEWISE) 나머지만 녹화

```
batch_descriptor = forward_context.batch_descriptor
if batch_descriptor not in self.concrete_cudagraph_entries:
    self.concrete_cudagraph_entries[batch_descriptor] = CUDAGraphEntry(
        batch_descriptor=batch_descriptor)
```

