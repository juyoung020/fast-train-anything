# 파이프라인 단계의 순전파 조각을 역전파 사용자 직전에 복제해 활성값 저장 대신 재계산(선택적으로 소비 조각에 병합) (`rematerialize-to-peak-memory`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `memory-capacity`
- 사용 저장소: 2개

다른 이름: 살아 있는 값 총량(최대 메모리)이 한도를 넘으면 값을 저장 대신 사용 직전 재계산 / 파이프라인 단계의 순전파 조각을 역전파 사용자 직전에 복제해 활성값 저장 대신 재계산(선택적으로 소비 조각에 병합)

## 사례

### [openxla/shardy](../../analyses/openxla__shardy.md)

- 근거: [docs/mpmd/mpmd_optimize_passes.md · -mpmd-remat-fragment](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/mpmd/mpmd_optimize_passes.md)
- 학습에 쓰는 법: 파이프라인 병렬에서 마이크로배치 활성값 메모리를 재계산으로 줄인다

```
Finds pairs of fragments (forward+backward) that need to be rematerialized
and clones every forward fragment before its backward user
```

### [openxla/xla](../../analyses/openxla__xla.md)

- 근거: [xla/hlo/transforms/simplifiers/hlo_rematerialization.h · HloRematerialization](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/simplifiers/hlo_rematerialization.h)
- 학습에 쓰는 법: jax.checkpoint 정책과 함께, 메모리 한도를 넘는 큰 배치 학습에서 자동 재계산
- 함정: 이후 CSE 가 재계산을 다시 합쳐 효과를 지움 — 코드 생성 직전에 실행해야 함

```
// HLO pass which rematerializes instructions to reduce peak memory use, where
// memory use is defined as the total size of all live HLO instruction
// values. Parameters and constants are included in memory use estimates.
// CSE will undo the effects of this optimization and should not be run after
```

