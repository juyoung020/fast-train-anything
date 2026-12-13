# For hot measurements, predict and grow batch repeat count to the target time, removing timer resolution issues (`hot-batch-size-prediction`)

- Category: `measurement`
- Bottleneck: `launch-overhead`, `measurement-error`
- Repositories: 1

Also known as: Hot measurement predicts and increases the batch iteration count to fit the target time, removing timer-resolution problems

## Cases

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- Evidence: [nvbench/detail/measure_hot.cu · predict_batch_size, grow_batch_size](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_hot.cu)
- Use in training: Time very short kernels bundled several times and divide by the iteration count
- Pitfalls: Raise the hot minimum sample count to the cold sample count (when cold has already converged)

