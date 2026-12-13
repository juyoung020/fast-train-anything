# Express dims per op as shared factors (compound factors for reshape) so one rule, same factor same axis, propagates through all ops (`factor-based-sharding-rule`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `developer-time`
- Repositories: 1

Also known as: Express each op's dimensions as shared factors (compound factors for reshape) so one rule, 'the same factor is sharded along the same axis', propagates through every op

## Cases

### [openxla/shardy](../../analyses/openxla__shardy.md)

- Evidence: [docs/propagation.md · Operation sharding rule / Compound factors](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/propagation.md), [shardy/dialect/sdy/transforms/propagation/basic_factor_propagation.cc · BasicFactorPropagation](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/shardy/dialect/sdy/transforms/propagation/basic_factor_propagation.cc)
- Use in training: Even when hand-writing distributed code, writing tensor dimensions as 'shared factors' mechanically shows which op needs communication after it
- Pitfalls: When one dimension splits into several factors in a reshape, the factor sizes must be stored to judge whether sharding is possible

```
**Shardy propagates sharding axes along factors instead of dimensions**.
The dimension of size 8 here is essentially composed of the factors 2 and 4,
```

