# dense/bitmasked/pointer/dynamic 노드를 쌓은 계층 희소 자료구조와 활성 블록 목록 생성(listgen) (`sparse-hierarchical-snode`)

- 분류: `memory-layout`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- 근거: [taichi/runtime/llvm/runtime_module/node_bitmasked.h · Bitmasked](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/runtime/llvm/runtime_module/node_bitmasked.h), [taichi/runtime/llvm/runtime_module/runtime.cpp · element_listgen_root](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/runtime/llvm/runtime_module/runtime.cpp)
- 학습에 쓰는 법: 입자가 차지한 격자 칸만 메모리·계산 (MPM·유체)
- 함정: 희소 구조의 listgen 은 매 struct-for 마다 비용 — 활성 블록 수가 적을 때만 이득(추정)

