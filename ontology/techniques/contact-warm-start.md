# Warm-start with previous-frame contact impulses + bias-free relaxation pass (`contact-warm-start`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Warm start from previous-frame contact impulses + unbiased relaxation pass

## Cases

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- Evidence: [src/dynamics/solver/plugin.rs · warm_start / solve_contacts::<true> / solve_contacts::<false> (Relax) / StoreContactImpulses](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/plugin.rs)
- Use in training: Start contact-solve iterations from the previous solution to converge in fewer iterations

