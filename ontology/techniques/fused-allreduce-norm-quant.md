# all-reduce + 잔차 더하기 + RMSNorm + FP8/FP4 양자화를 한 커널로 (`fused-allreduce-norm-quant`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu · HasRMSNorm<Pattern>, allreduce_fusion_kernel_twoshot_sync](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu)
- 학습에 쓰는 법: 텐서 병렬 학습·추론에서 통신 뒤 곧바로 오는 원소별 연산을 통신 커널 에필로그에 붙여 메모리 왕복을 없앤다
- 함정: 토큰 수가 kOneShotMaxToken 이하면 one-shot, 넘으면 two-shot 으로 경로가 갈림

