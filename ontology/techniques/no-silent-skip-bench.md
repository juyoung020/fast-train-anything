# Benchmarks and tests must not pass silently when the required device is missing or setup fails (`no-silent-skip-bench`)

- Category: `verification`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Keep benchmarks and tests from passing falsely when the needed device is absent or setup fails

## Cases

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [crates/lbm-gpu/tests/throughput.rs · admit_gpu](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/tests/throughput.rs)
- Use in training: In GPU training benchmarks and CI, prevent silently falling back to the CPU and passing when CUDA is not detected.
- Pitfalls: Allowing a skip on the error text ('no GPU device') alone is not acceptable (the test states this).

```
/// A required device or a failed setup must never turn a benchmark into a passing no-op.
Err(Error::NoDevice) if !required => Ok(None),
Err(error) => Err(error),
```

