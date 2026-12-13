# Submit to Slurm clusters through the same async API (`slurm-async-submission`)

- Category: `scheduling-batching`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Submit to a Slurm cluster with the same async API

## Cases

### [gerlero/foamlib](../../analyses/gerlero__foamlib.md)

- Evidence: [src/foamlib/_cases/slurm.py · AsyncSlurmFoamCase](https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_cases/slurm.py)
- Use in training: Switch between local and cluster runs with the same code to scale up sweeps.

