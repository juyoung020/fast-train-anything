# 지면 효과·대칭을 거울 위치 평가로 처리(대칭 패널을 만들지 않음) (`symmetry-in-kernel`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 대칭 경계를 거울상 평가점으로 커널 안에서 처리(반쪽 격자만 저장) / 지면 효과·대칭을 거울 위치 평가로 처리(대칭 패널을 만들지 않음)

## 사례

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · kernel_symmetry](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh), [vlm/backends/cpu/src/vlm_backend_cpu_kernels.ispc · kernel_symmetry](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cpu/src/vlm_backend_cpu_kernels.ispc)
- 학습에 쓰는 법: 좌우 대칭 문제는 미지수를 절반으로 — 영향행렬·LU 비용이 1/4~1/8.

### [techwinder/flow5](../../analyses/techwinder__flow5.md)

- 근거: [flow5-lib/analysis3d/p3analysis.cpp · 주석 To avoid building a symmetric panel, calculate the influence of this panel at a symmetric point below the surface](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/p3analysis.cpp)
- 학습에 쓰는 법: 거울 대칭은 데이터 복제 대신 평가점 반전으로.

