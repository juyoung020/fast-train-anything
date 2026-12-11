# PDL(griddepcontrol / cudaGridDependencySynchronize)로 앞 커널 꼬리와 다음 커널 프롤로그를 겹침 (`programmatic-dependent-launch`)

- 분류: `launch-sync`
- 병목: `latency-bound`, `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/kernels/xqa/defines.h · ENABLE_PDL (0 no PDL, 1 naive, 2 aggressive)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/defines.h), [cpp/kernels/xqa/mha_sm90.cu · preExit, acqBulk](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu), [cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu · allreduce_fusion_kernel_oneshot_lamport (cudaGridDependencySynchronize)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu)
- 학습에 쓰는 법: 작은 커널이 줄지어 도는 디코드·환경 스텝에서 런치 사이 빈 시간을 줄인다(CUDA Graph 와 함께)
- 함정: 앞 커널 출력에 의존하는 읽기는 반드시 의존 동기화 뒤로 — 그 전에는 주소 계산·상수 적재만

