# 생산자 융합→소비자 융합 사이에 넘길 텐서 집합을 최소 컷(igraph)으로 골라 나머지는 소비자 쪽에서 재계산, 행렬곱·축소·난수 출력은 반드시 저장 (`min-cut-fusion-boundary-remat`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [Lightning-AI/lightning-thunder](../../analyses/Lightning-AI__lightning-thunder.md)

- 근거: [thunder/core/rematerialization.py · find_cut / rematerialize](https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/core/rematerialization.py)
- 학습에 쓰는 법: 순전파→역전파 사이 저장 활성값을 '바이트 최소'로 고르고 값싼 원소별 연산은 역전파 융합 안에서 재계산
- 함정: 생산자·소비자 실행기가 다르면 소비자가 융합 못 하는 연산 출력은 생산자에 고정

```
# We are going to use the igraph library to find the minimal cut between the
# producer and the consumer.
# This is needed to avoid rematerializing random or expensive primitives.
tags = {prims.OpTags.REDUCTION_OP, prims.OpTags.RANDOM_OP, prims.OpTags.MATMUL_OP}
required_producer_vars += tuple(chain.from_iterable(
    (y for y in x.flat_outs) for x in producer.subsymbols if has_tags(x, tags)))
```

