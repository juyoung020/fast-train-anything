# Name tensor axes logically (batch, embed, mlp...) and map them to data/model mesh axes by priority rules (`logical-axis-sharding-rules`)

- Category: `multi-device`
- Bottleneck: `communication`, `developer-time`
- Repositories: 2

Also known as: Attach logical names (batch, embed, mlp...) to tensor axes and map to data/model mesh axes via priority rules / linen.partitioning: logical axis name to mesh axis rules

## Cases

### [google-research/t5x](../../analyses/google-research__t5x.md)

- Evidence: [t5x/partitioning.py · standard_logical_axis_rules, PjitPartitioner](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/partitioning.py)
- Use in training: Experiment with sharding by changing rules only, no model code changes

### [google/flax](../../analyses/google__flax.md)

- Evidence: [flax/linen/partitioning.py · with_sharding_constraint, logical_axis_rules](https://github.com/google/flax/blob/485e81854669c5464699cec8fb982a67977d5e75/flax/linen/partitioning.py)
- Use in training: Sharding rule experiments

