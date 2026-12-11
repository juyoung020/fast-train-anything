# samayala22/tinyvlm

- 분야: 와류 격자법(VLM) 포텐셜 유동 / C++, CPU(ISPC + Taskflow)·GPU(CUDA)

## 속도 주장
- 공개 속도 수치 없음

## 속도를 낸 방법
- 영향 행렬을 `kernel_influence<bx,by>` 템플릿 블록으로 조립
- 조밀 LU는 cuSOLVER `cusolverDnSgetrf` (`vlm/backends/cuda/src/vlm_backend_cuda_solvers.cu`)
- Taskflow `cudaflow`(`vlm_backend_cuda.cu`)로 그래프 기반 실행 (추정)
- CPU는 ISPC SIMD + Taskflow

## 검증
- `tests/vlm_elliptic_coeffs.cpp`: 타원익 해석해와 CL/CD 오차 비교
