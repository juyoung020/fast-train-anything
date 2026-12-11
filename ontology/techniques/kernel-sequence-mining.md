# 자주 반복되는 커널 열을 찾아 융합 후보로 표시 (`kernel-sequence-mining`)

- 분류: `diagnose`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- 근거: [hta/analyzers/cuda_kernel_analysis.py · CudaKernelAnalysis.get_frequent_cuda_kernel_sequences](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/cuda_kernel_analysis.py)
- 학습에 쓰는 법: 같은 작은 커널 열이 매 스텝 반복되면 Triton/torch.compile 융합이나 CUDA Graph 대상

