# 커널 머리에 T.pdl_sync() 로 앞 커널 꼬리와 겹침(get_pdl 설정) (`programmatic-dependent-launch`)

- 분류: `launch-sync`
- 병목: `gpu-idle`, `latency-bound`, `launch-overhead`, `tail-latency`
- 사용 저장소: 3개

다른 이름: PDL 로 앞 커널(split-KV) 꼬리와 뒤 커널(combine) 시작을 겹침 / PDL(griddepcontrol / cudaGridDependencySynchronize)로 앞 커널 꼬리와 다음 커널 프롤로그를 겹침 / 커널 머리에 T.pdl_sync() 로 앞 커널 꼬리와 겹침(get_pdl 설정)

## 사례

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/kernels/xqa/defines.h · ENABLE_PDL (0 no PDL, 1 naive, 2 aggressive)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/defines.h), [cpp/kernels/xqa/mha_sm90.cu · preExit, acqBulk](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu), [cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu · allreduce_fusion_kernel_oneshot_lamport (cudaGridDependencySynchronize)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu)
- 학습에 쓰는 법: 작은 커널이 줄지어 도는 디코드·환경 스텝에서 런치 사이 빈 시간을 줄인다(CUDA Graph 와 함께)
- 함정: 앞 커널 출력에 의존하는 읽기는 반드시 의존 동기화 뒤로 — 그 전에는 주소 계산·상수 적재만

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- 근거: [docs/20250422-new-kernel-deep-dive.md · Programmatic Dependent Launch](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- 학습에 쓰는 법: 연속된 작은 커널(스텝 → 보상 → 리셋)의 launch 공백을 PDL 로 메운다
- 함정: 뒤 커널은 griddepcontrol.wait 전에 앞 커널 결과를 읽으면 안 됨

### [deepseek-ai/TileKernels](../../analyses/deepseek-ai__TileKernels.md)

- 근거: [tile_kernels/mhc/sinkhorn_cuda.py · T.pdl_sync()](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_cuda.py)
- 학습에 쓰는 법: 작은 커널 연쇄의 런치 틈을 줄인다.

