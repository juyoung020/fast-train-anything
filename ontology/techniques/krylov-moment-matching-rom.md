# Arnoldi (one-sided, two-sided, rational, MIMO) moment-matching ROM at interpolation points, restart at r-1 if unstable (`krylov-moment-matching-rom`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Moment-matching ROMs at interpolation points via Arnoldi (one-sided, two-sided, rational, MIMO), restart with r-1 if unstable

## Cases

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- Evidence: [sharpy/rom/krylov.py · Krylov (algorithm, frequency, r, restart_arnoldi)](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/krylov.py), [sharpy/rom/utils/krylovutils.py · construct_krylov, mgs_ortho, lu_factor](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/utils/krylovutils.py)
- Use in training: Build surrogate dynamics as low-order models matching only the frequency band of interest (interpolation points).
- Pitfalls: Krylov ROMs have no stability guarantee, so the restart_arnoldi option retries with lower order

