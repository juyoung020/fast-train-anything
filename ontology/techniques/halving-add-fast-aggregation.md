# fast-aggregation — int8 부분합을 vrhaddq_s8(반올림 반값 덧셈) 로 트리 합산해 넓히기(widen) 없이 누적 (`halving-add-fast-aggregation`)

- 분류: `precision`
- 병목: `instruction-throughput`
- 사용 저장소: 1개

다른 이름: fast-aggregation — int8 부분합을 vrhaddq_s8(반올림 반값 덧셈) 로 트리 합산해 넓히기(widen) 없이 누적, 스케일은 나중에 2^단계로 보정

## 사례

### [microsoft/T-MAC](../../analyses/microsoft__T-MAC.md)

- 근거: [python/t_mac/intrins/tbl.cc · vrhaddq_s8 (adder)](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/python/t_mac/intrins/tbl.cc), [tests/test_halving_adder.cc · 반값 덧셈 테스트](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/tests/test_halving_adder.cc)
- 효과: claim: 추가 10%~20%; source: README.md; conditions: -fa 플래그
- 학습에 쓰는 법: 결과 변경형 최적화 — 평가 점수로 허용 여부 판정 후 사용
- 함정: 반값 덧셈마다 하위 비트 손실 — 정확도 저하(그래서 기본 꺼짐)

```
lhs = vrhaddq_s8(lhs, adder.get());
```

