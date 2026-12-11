# 오프로드 안의 전역 원자 리덕션(add/max/min)을 스레드 로컬 버퍼 누적 후 스레드당 원자 1번으로 자동 변환 (`thread-local-reduction`)

- 분류: `kernel-structure`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- 근거: [taichi/transforms/make_thread_local.cpp · find_global_reduction_destinations](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/make_thread_local.cpp)
- 학습에 쓰는 법: 보상 합·통계 같은 전역 합산은 스레드 로컬 누적 → 워프 리덕션 → 원자 1번
- 함정: 같은 목적지에 일반 load/store가 섞이면 적용 안 됨(maybe_same_address 보수적 분석)

```
// Find the destinations of global atomic reductions that can be demoted into TLS buffer.
// 같은 주소에 다른 load/store/다른 종류 원자 연산이 있으면 제외
```

