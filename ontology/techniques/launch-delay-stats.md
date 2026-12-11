# CPU 런치 API와 GPU 커널을 correlation id로 짝지어 런치 지연·짧은 커널 통계 (`launch-delay-stats`)

- 분류: `diagnose`
- 병목: `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- 근거: [hta/analyzers/cuda_kernel_analysis.py · CudaKernelAnalysis.cuda_kernel_launch_stats](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/cuda_kernel_analysis.py)
- 학습에 쓰는 법: 작은 MLP 정책·환경 스텝 커널이 수 us라면 런치 바운드 여부를 이 통계로 확정
- 함정: GPU 실행 시간보다 CPU 런치 시간이 긴 커널(runtime_cutoff 이하)이 많으면 런치 바운드

```
# cudaLaunchKernel/ExC/MemcpyAsync/MemsetAsync 의 correlation 으로 GPU 이벤트와 조인
runtime_cutoff: int = 50, launch_delay_cutoff: int = 100
```

