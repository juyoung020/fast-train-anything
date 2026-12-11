# 스레드 1개 = 궤적 1개 (`thread-per-entity`)

- 분류: `kernel-structure`
- 병목: `launch-overhead`, `low-occupancy`, `memory-roundtrip`
- 사용 저장소: 3개

다른 이름: 기체 1대 = 스레드 1개 / 스레드 1개 = (평가점 i, 영향 패널 j) 쌍, 2D 템플릿 블록 / 스레드 1개 = 궤적 1개

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/cuda/kernels/tsit5_template.cu.in · tsit5_fwd_one](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in)
- 학습에 쓰는 법: 병렬 환경 수만 개의 연속 동역학 적분을 환경당 스레드 하나로 한 커널에서 끝낸다.
- 함정: CUDA tsit5 템플릿은 궤적당 스칼라 파라미터 하나만

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [jsbsim_f16_cuda/fused_core.py · stick_step](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- 학습에 쓰는 법: 독립 개체가 수만 개인 RL 시뮬은 개체당 스레드 하나로 전 프레임 계산을 한 커널에 넣는다.

```
extern "C" __global__ void __launch_bounds__(128)
stick_step(int N, int n_sub, CORE_ARGS, ...)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    Core c; core_load(c, P, i, N);
```

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · kernel_influence<X,Y> (__launch_bounds__(X*Y*Z))](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh)
- 학습에 쓰는 법: N×M 상호작용(영향행렬·쌍 거리)은 2D 그리드로 펴고 블록 크기를 템플릿 상수로 박는다.

