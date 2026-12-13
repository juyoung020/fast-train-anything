# Delete large field files of failed runs, keep only logs and convergence history (`failed-run-artifact-cleanup`)

- Category: `data-pipeline`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Delete large field files of failed runs and keep only logs and convergence records

## Cases

### [OwenTWebb/slipstream](../../analyses/OwenTWebb__slipstream.md)

- Evidence: [backend/app/runner.py · Runner._clean_if_failed](https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/runner.py)
- Use in training: For failed training runs, delete checkpoints and keep only logs and curves to protect disk space

