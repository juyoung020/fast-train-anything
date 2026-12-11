# 블록 그래프에 블록 크기 가중 근사 최소 차수(AMD) 소거 순서, 몫 그래프로 fill 을 명시적으로 만들지 않음 (`approximate-minimum-degree-ordering`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- 근거: [src/graph/elimination_order.cpp · 근사 최소 차수(Amestoy-Davis-Duff 1996)](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/graph/elimination_order.cpp), [src/graph/symbolic_factorization.cpp · 기호 분해](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/graph/symbolic_factorization.cpp)
- 학습에 쓰는 법: SLAM·번들조정·다물체 계처럼 블록 희소 헤시안을 갖는 학습 내부 최적화에서 소거 순서를 먼저 정해 fill 최소화

```
// Approximate minimum degree (Amestoy, Davis, Duff, SIAM J. Matrix Anal. Appl.
// 17(4), 1996) on the block graph, with every degree weighted by block size.
// The elimination graph is kept as a quotient graph ... so fill is never formed explicitly.
```

