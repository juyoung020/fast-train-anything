# Split flight data generation into array jobs with --shard i --n-shards N (`shard-data-generation`)

- Category: `cpu-parallel`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Split flight data generation into array jobs via --shard i --n-shards N

## Cases

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- Evidence: [scripts/generate_flights.py · --shard / --n-shards](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/scripts/generate_flights.py), [cluster/gen_data.sbatch · sbatch array](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/cluster/gen_data.sbatch)
- Use in training: Generate offline datasets (expert trajectories, simulated flights) as independent shard jobs via cluster array jobs.

