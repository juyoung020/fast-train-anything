# 층 반복 while 루프에서 집합통신을 다음 반복으로 밀어 다음 층 계산 전체와 겹침(루프 peeling) (`collective-pipeliner-next-iter`)

- 분류: `communication-overlap`
- 병목: `communication`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openxla/xla](../../analyses/openxla__xla.md)

- 근거: [xla/hlo/transforms/collectives/collective_pipeliner.h · CollectivePipeliner](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/collectives/collective_pipeliner.h)
- 학습에 쓰는 법: scan 으로 쌓은 트랜스포머 층에서 reduce-scatter/all-gather 를 다음 층 계산으로 숨긴다
- 함정: 루프 바깥에 한 반복을 벗겨내므로 코드 크기·버퍼 하나 더 필요

```
// while (i < LAYERS, x_prev, y_prev) {
//   xg = all-reduce(x_prev)
//   yg = all-reduce(y_prev)
//   x = computation(p0)
//   y = computation(p1)
//   x_prev = x
```

