# toeverything/AFFiNE (relevance: none)

- 지식베이스·화이트보드 앱이다(TypeScript와 Rust napi 모듈). 학습·시뮬과는 무관하다.
- 참고할 작은 습관 하나: `packages/backend/native/benchmark/index.js`는 Rust 토큰 카운터와 tiktoken의 **결과가 같은지 `assert.strictEqual`로 먼저 확인한 뒤** tinybench(100회, warmup)로 속도를 비교한다. 포팅한 커널을 벤치할 때 그대로 쓸 수 있는 패턴이다.
- 프론트 그래픽 연산은 Performance API의 mark/measure로 감싸 계측한다(`blocksuite/framework/std/src/gfx/perf.ts::measureOperation`).
- 출처: https://github.com/toeverything/AFFiNE/blob/6de1c7336e00f563cd35607ba5f213035ed6bda2/packages/backend/native/benchmark/index.js
