# 격자 볼츠만 AA 패턴 — 버퍼 하나로 충돌과 스트리밍을 제자리에서 (`aa-inplace-streaming`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [crates/lbm-gpu/src/lbm.wgsl · collide / population_index / aa_coords (AA_MODE override)](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/src/lbm.wgsl), [docs/manual/fluid/gpu.md · Streaming layouts](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md)
- 효과: claim: 셀 갱신당 152 바이트(두 버퍼 304), RTX 4090 128³ 3897 vs 2578 MLUPS, 128³에서 152 MiB 버퍼 하나 절약; source: docs/manual/fluid/gpu.md; conditions: D3Q19 TRT f32
- 학습에 쓰는 법: 격자형 상태(유체·열·확산)를 RL 환경에 넣을 때 메모리 대역폭 한계 커널은 읽은 주소에만 쓰는 제자리 갱신으로 트래픽을 절반으로.
- 함정: 경계 규칙이 다른 링크의 충돌 후 값을 덮어쓰지 않게 gather 패스 후 scatter 패스로 분리해야 한다.
- 함정: 64³처럼 캐시에 들어가는 크기에서는 두 방식 차이가 작고 실행마다 흔들린다.

```
// Even steps read a cell and write its opposite directions; odd steps read opposite
// directions at the upstream neighbours and write each outgoing direction at the
// downstream neighbour. Each thread writes exactly the addresses it read, so distinct
// cells never race.
```

