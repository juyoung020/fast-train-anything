# 생산자 버퍼를 소비자가 필요로 하는 창 크기로 접어(모듈로 인덱스 링 버퍼) 캐시에 상주, 레지스터 할당이면 벡터폭 배수로 올림 (`storage-folding-ring-buffer`)

- 분류: `memory-saving`
- 병목: `cache-miss`, `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [halide/Halide](../../analyses/halide__Halide.md)

- 근거: [src/StorageFolding.cpp · fold_storage / StorageFolding](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/StorageFolding.cpp)
- 학습에 쓰는 법: 시간 스텝 스텐실·n-스텝 리턴·프레임 스택처럼 최근 k개만 필요한 버퍼는 전체 대신 k칸 링 버퍼로
- 함정: 벡터화된 접근이 접기 경계를 넘으면 밀집 벡터 접근이 gather/scatter 로 변함 — 벡터화 축으로는 기본적으로 접지 않음

```
// Fold the storage of a function in a particular dimension by a particular factor
// ... Allocations in registers are still folded, with the
// factor rounded up to a multiple of the width, so that register rotation can
// move whole vectors.
```

