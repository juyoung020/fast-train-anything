# Fit a DMD matrix (x' ~ A[x;u]) to sim data by pseudoinverse and use it as a linear surrogate (`dmd-linear-surrogate`)

- Category: `model-reduction`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Fit a DMD matrix (x' ≈ A[x;u]) from sim data with a pseudo-inverse and replace the model with a linear surrogate

## Cases

### [nasa/progpy](../../analyses/nasa__progpy.md)

- Evidence: [src/progpy/data_models/dmd.py · from_data (dmd_matrix = np.dot(xprime_mat, np.linalg.pinv(x_mat))), from_model](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/data_models/dmd.py)
- Use in training: Replace an expensive physics model with a linear surrogate for large MC and RL rollouts.
- Pitfalls: Accuracy may drop near nonlinear events (inferred).

