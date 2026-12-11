# 반복마다 한 칸씩 이동하는 적재는 이전 반복 값을 레지스터로 넘겨(loop carry) 중복 로드 제거 (`loop-carried-load-reuse`)

- 분류: `registers-occupancy`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [halide/Halide](../../analyses/halide__Halide.md)

- 근거: [src/LoopCarry.cpp · LoopCarryOverLoop](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/LoopCarry.cpp)
- 학습에 쓰는 법: 1D 스텐실·필터 커널에서 이웃 원소를 매번 다시 읽지 말고 레지스터로 회전
- 함정: 운반 값 수만큼 레지스터 사용 증가(max_carried_values 제한)

```
/** If an integer expression varies linearly with the variables in the
/** Carry loads over a single For loop body. */
```

