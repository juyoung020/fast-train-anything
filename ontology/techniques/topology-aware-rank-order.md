# Reorder ranks by physical topology (same block/rack) on GCP clusters so neighbor ranks communicate locally (`topology-aware-rank-order`)

- Category: `multi-device`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: Reorder ranks by physical topology (same block/rack) on GCP clusters to keep neighbor-rank communication close

## Cases

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- Evidence: [src/olmo_core/launch/reorder_ranks_in_gcp.py · main](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/launch/reorder_ranks_in_gcp.py)
- Use in training: In multi-node ring/pipeline communication, rank order = physical distance.
- Pitfalls: Depends on the cloud metadata server.

