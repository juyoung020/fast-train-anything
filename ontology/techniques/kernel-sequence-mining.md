# Find frequently repeated kernel sequences and mark them as fusion candidates (`kernel-sequence-mining`)

- Category: `diagnose`
- Bottleneck: `launch-overhead`, `memory-roundtrip`
- Repositories: 1

## Cases

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- Evidence: [hta/analyzers/cuda_kernel_analysis.py · CudaKernelAnalysis.get_frequent_cuda_kernel_sequences](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/cuda_kernel_analysis.py)
- Use in training: Small kernel sequences repeated every step are targets for Triton/torch.compile fusion or CUDA Graphs

