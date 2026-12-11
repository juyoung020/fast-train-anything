# 직렬 루프에서 이전 반복이 이미 계산한 생산자 값은 건너뛰고 새로 필요한 부분만 계산(소비자 우선 순서로 워밍업 가드) (`sliding-window-recompute-elimination`)

- 분류: `cache-blocking`
- 병목: `algorithmic-complexity`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [halide/Halide](../../analyses/halide__Halide.md)

- 근거: [src/SlidingWindow.cpp · SlidingWindowOnFunctionAndLoop / InjectWarmupGuards](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/SlidingWindow.cpp)
- 학습에 쓰는 법: 겹치는 창(이동 평균·프레임 스택 관측·GAE 역방향 누적)은 매 스텝 재계산 대신 증분 계산
- 함정: 직렬 루프에서만 성립 — 그 루프를 parallel 로 바꾸면 재사용이 사라짐

```
//   1. Order the Funcs realized around it consumers-first, so that by the time
//      we slide a Func we know how far back its consumers start, and can warm
//      it up in time for them (SlidingWindow::consumers_first).
//   2. Slide each one, rewinding the loop min further as needed
```

