# Insert explicit reshards where propagated operand sharding differs from what the op needs, and (`explicit-reshard-to-collectives`)

- Category: `communication-overlap`
- Bottleneck: `communication`
- Repositories: 1

Also known as: After propagation, insert explicit reshard where the operand sharding differs from the op's requirement and lower reshard to collectives such as all-gather, all-to-all and reduce-scatter

## Cases

### [openxla/shardy](../../analyses/openxla__shardy.md)

- Evidence: [shardy/dialect/sdy/transforms/export/insert_explicit_reshards.cc · InsertExplicitReshardsPass](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/shardy/dialect/sdy/transforms/export/insert_explicit_reshards.cc), [shardy/dialect/sdy/transforms/export/reshard_to_collectives.cc · ReshardToCollectivesPass](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/shardy/dialect/sdy/transforms/export/reshard_to_collectives.cc)
- Use in training: Visually check and adjust the communication locations of a distributed training graph at the IR level
- Pitfalls: With implicit resharding the partitioner may pick inefficient communication - make it explicit so communication is visible in the IR

