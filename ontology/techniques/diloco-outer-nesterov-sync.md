# DiLoCo: several inner steps per replica, then sync via outer Nesterov SGD (less frequent DCN communication) (`diloco-outer-nesterov-sync`)

- Category: `parallelism-data`
- Bottleneck: `network-bandwidth`
- Repositories: 1

Also known as: DiLoCo: after several inner steps per replica, synchronize with an outer Nesterov SGD (less DCN communication frequency)

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/src/maxtext/trainers/diloco/diloco.py · build_diloco_state outer sgd nesterov](https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/src/maxtext/trainers/diloco/diloco.py)
- Use in training: Training on clusters linked by slow networks

