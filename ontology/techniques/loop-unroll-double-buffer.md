# 반복 횟수 알려진 루프를 2배 언롤(홀수면 첫 반복 peel)해 반복 간 입력·출력 이중 버퍼링 (`loop-unroll-double-buffer`)

- 분류: `async-pipelining`
- 병목: `communication`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openxla/xla](../../analyses/openxla__xla.md)

- 근거: [xla/backends/gpu/hlo/transforms/double_buffer_loop_unrolling.h · DoubleBufferLoopUnrolling (kDoubleBuffer / kFullUnroll)](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/transforms/double_buffer_loop_unrolling.h)
- 학습에 쓰는 법: lax.scan 롤아웃·층 루프에서 unroll=2 로 다음 반복 데이터 준비를 현재 계산과 겹친다
- 함정: 반복 횟수를 컴파일 시간에 알아야 함, 언롤하면 호출 그래프가 평탄화되어 컴파일 시간 증가

```
//   This pass performs the unrolling-by-2 loop transformation
//   to effectively achieve double buffering between inputs and outputs
//   For odd number of iterations, the first iteration of the loop will be
//   peeled outside of the while loop to make the trip count an even number,
```

