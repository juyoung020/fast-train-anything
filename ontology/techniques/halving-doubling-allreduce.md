# 재귀적 벡터 절반·거리 두 배(reduce-scatter) + 역순 all-gather 로 2·lg(P) 단계만에 all-reduce (`halving-doubling-allreduce`)

- 분류: `algo-selection`
- 병목: `communication`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [pytorch/gloo](../../analyses/pytorch__gloo.md)

- 근거: [docs/algorithms.md · allreduce_halving_doubling](https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/docs/algorithms.md), [gloo/allreduce_halving_doubling.h · AllreduceHalvingDoubling](https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/gloo/allreduce_halving_doubling.h)
- 학습에 쓰는 법: 고지연 망(TCP)에서는 단계 수가 적은 halving-doubling, 저지연 고대역에서는 링
- 함정: P 가 2의 거듭제곱이 아니면 블록 처리 추가 필요

