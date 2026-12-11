# 같은 커널을 CPU(LLVM x64/arm64) 백엔드로 실행 (`cpu-build-of-gpu-source`)

- 분류: `verification`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 3개

다른 이름: 같은 .cu.in 을 __CUDACC__ 아니면 stdin 읽는 host main 으로 빌드 / 같은 시뮬 코드를 CPU 백엔드(mw_cpu)로 실행 / 같은 커널을 CPU(LLVM x64/arm64) 백엔드로 실행

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/cuda/kernels/tsit5_template.cu.in · #ifdef __CUDACC__ (host/device dual)](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in)
- 학습에 쓰는 법: GPU 없는 CI 에서도 커널 로직을 테스트한다.

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/cpu_exec.cpp · ThreadPoolExecutor](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cpu_exec.cpp)
- 학습에 쓰는 법: GPU 버그를 CPU 디버거·시각화로 재현

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- 근거: [taichi/transforms/make_cpu_multithreaded_range_for.cpp · make_cpu_multithreaded_range_for](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/make_cpu_multithreaded_range_for.cpp)
- 학습에 쓰는 법: GPU 결과를 CPU 백엔드와 대조

