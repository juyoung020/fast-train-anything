# Streaming gradients into a frequent directions sketch (dim columns of memory) (`frequent-directions-sketch`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Receive gradients as a stream and sketch with frequent directions (memory dim columns)

## Cases

### [mathLab/ATHENA](../../analyses/mathLab__ATHENA.md)

- Evidence: [athena/active.py · ActiveSubspaces._frequent_directions](https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/active.py)
- Use in training: Track only the principal directions online without storing the gradients and features produced by each rollout.
- Pitfalls: An SVD is done per gradient so compute does not drop - it is for memory savings

```
s = np.array([next(gradients) for _ in range(self.dim)]).T
for grad in gradients:
    evects, sigma = np.linalg.svd(s, full_matrices=False)[:2]
    s = np.dot(evects, np.sqrt(np.diag(sigma**2) - (sigma[-1]**2) * np.eye(self.dim)))
    s[:, -1] = grad
```

