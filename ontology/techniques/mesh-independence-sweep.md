# Auto-rerun coarse→medium→fine; trust the coarser grid if adjacent Cd differ within 2% (`mesh-independence-sweep`)

- Category: `measurement`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Automatic coarse->medium->fine reruns, trusting the coarser grid if the adjacent Cd difference is within 2%

## Cases

### [OwenTWebb/slipstream](../../analyses/OwenTWebb__slipstream.md)

- Evidence: [backend/app/mesh.py · next_step (DEFAULT_TOL_PCT = 2.0)](https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/mesh.py)
- Use in training: When generating surrogate-training data, choose resolution by an accuracy tolerance to build data at the cheapest sufficient resolution

