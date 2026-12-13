# fast-aggregation: tree-sum int8 partial sums with vrhaddq_s8 (rounding halving add), accumulating without widening (`halving-add-fast-aggregation`)

- Category: `precision`
- Bottleneck: `instruction-throughput`
- Repositories: 1

Also known as: fast-aggregation - sum int8 partial sums as a tree with vrhaddq_s8 (rounding halving add) to accumulate without widening, correcting the scale later by 2^levels

## Cases

### [microsoft/T-MAC](../../analyses/microsoft__T-MAC.md)

- Evidence: [python/t_mac/intrins/tbl.cc · vrhaddq_s8 (adder)](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/python/t_mac/intrins/tbl.cc), [tests/test_halving_adder.cc · halving-add test](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/tests/test_halving_adder.cc)
- Effect: claim: an extra 10%-20%; source: README.md; conditions: -fa flag
- Use in training: A result-changing optimization - use it only after judging acceptability by an evaluation score
- Pitfalls: Every halving add loses low bits - accuracy drops (so it is off by default)

```
lhs = vrhaddq_s8(lhs, adder.get());
```

