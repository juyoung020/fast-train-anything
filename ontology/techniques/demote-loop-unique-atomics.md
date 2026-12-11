# 루프 인덱스로 유일하게 접근되는 주소의 원자 연산을 load-add-store로 강등 (`demote-loop-unique-atomics`)

- 분류: `kernel-structure`
- 병목: `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- 근거: [taichi/transforms/demote_atomics.cpp · DemoteAtomics](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/demote_atomics.cpp)
- 학습에 쓰는 법: 사용자가 습관적으로 쓴 atomic += 를 컴파일러가 안전할 때만 일반 연산으로
- 함정: 유일성 분석이 틀리면 경합 버그 — 분석은 loop_unique 표시와 SNode 접근 플래그에 의존

```
// $d' = load $a ; $e' = add $d' $b ; store [$a <- $e']   <-- added by demote_atomic
```

