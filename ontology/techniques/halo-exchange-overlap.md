# 첫 인덱스 슬랩 분할 + shard_map 안 lax.ppermute 로 2행 헤일로 교환 (`halo-exchange-overlap`)

- 분류: `multi-device`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 2개

다른 이름: @hide_communication — 경계 폭 영역을 먼저 계산·통신, 내부 계산은 다른 스트림에서 동시에 / 첫 인덱스 슬랩 분할 + shard_map 안 lax.ppermute 로 2행 헤일로 교환

## 사례

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [src/jaxrans/numerics/slabs.py · slab_stencil](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/numerics/slabs.py)
- 효과: claim: M6 1.08M 4×V100 1.8배, 메모리 장당 1/4; source: CHANGELOG.md; conditions: V100 32GB
- 학습에 쓰는 법: 단일 환경이 GPU 메모리를 넘으면 공간 슬랩 분할 + 헤일로.
- 함정: 통신 숨기기 명시 구현은 확인 안 됨 — 나머지 스텝은 XLA 분할에 맡김(CHANGELOG).

### [omlins/ParallelStencil.jl](../../analyses/omlins__ParallelStencil.jl.md)

- 근거: [src/ParallelKernel/hide_communication.jl · @hide_communication boundary_width block / ranges_outer ranges_inner](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/ParallelKernel/hide_communication.jl)
- 효과: claim: Piz Daint GPU 1024장까지 거의 이상적인 약한 확장; source: docs/src/overview.md; conditions: 3-D poro-hydro-mechanical
- 학습에 쓰는 법: 다중 GPU 환경 분할에서 경계만 먼저 계산해 통신을 시작하고 내부 계산으로 지연을 숨긴다.
- 함정: 블록 안에서 배열 브로드캐스트 문법을 쓰면 기본 스트림에서 실행되어 겹치기가 깨진다(문서).
- 함정: computation_calls>1 은 경계 계산이 내부 점에 의존하면 결과가 틀린다.

