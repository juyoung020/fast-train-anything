# 활성 AD 타입은 GPU 커널에 못 가게 컴파일 타입 특성으로 막고(su2_gpu_capable_v) 호스트 경로 유지 (`gpu-capability-type-gate`)

- 분류: `gpu-residency`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [su2code/SU2](../../analyses/su2code__SU2.md)

- 근거: [Common/include/code_config.hpp · SU2_ENABLE_CUDA_KERNELS (HAVE_CUDA && !CODI_FORWARD_TYPE)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/code_config.hpp)
- 학습에 쓰는 법: 같은 소스에서 미분/비미분 빌드를 낼 때 GPU 커널 진입 가능 타입을 컴파일 시점에 제한한다

