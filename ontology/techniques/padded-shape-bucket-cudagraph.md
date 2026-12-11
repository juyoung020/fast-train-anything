# 배치 크기를 미리 정한 버킷으로 패딩해 버킷별 CUDA Graph 재생(FULL/PIECEWISE) (`padded-shape-bucket-cudagraph`)

- 분류: `launch-sync`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 디코드 배치 크기 버킷별 CUDA Graph / 배치 크기를 미리 정한 버킷으로 패딩해 버킷별 CUDA Graph 재생(FULL/PIECEWISE)

## 사례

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

