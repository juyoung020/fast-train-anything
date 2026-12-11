# 조밀 영향행렬 LU 를 cuSOLVER getrf/getrs 로(작업버퍼 1회 할당) (`dense-lu-cusolver`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [vlm/backends/cuda/src/vlm_backend_cuda_solvers.cu · CUDA_LU::init (getrf_bufferSize) / factorize / solve](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/src/vlm_backend_cuda_solvers.cu)
- 학습에 쓰는 법: 작은~중간 조밀계는 작업 버퍼를 init 에서 한 번 잡고 반복 분해에 재사용.
- 함정: factorize·solve 마다 info 를 호스트로 복사 — 매 호출 장치 동기화
- 함정: cusolverDnSetStream(handle, 0) 기본 스트림 고정(주석 "mmmmh")

