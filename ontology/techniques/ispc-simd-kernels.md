# ISPC 로 CPU SIMD 커널 작성(uniform/varying 오버로드) (`ispc-simd-kernels`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [vlm/backends/cpu/src/vlm_backend_cpu_kernels.ispc · kernel_biosavart / kernel_influence (uniform·varying float<3> 오버로드)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cpu/src/vlm_backend_cpu_kernels.ispc)
- 학습에 쓰는 법: CPU 배치 환경 커널을 ISPC 로 쓰면 같은 소스로 SSE/AVX/AVX-512 SIMD 를 얻는다.
- 함정: 분기(RCUT 컷오프)는 SIMD 레인에서 마스크로 처리 — 비용 거의 그대로

