# When a row is too big for registers, reload from smem/GMEM instead of spilling; diagnose spills with NCU (`register-spill-avoid-reload`)

- Category: `registers-occupancy`
- Bottleneck: `memory-bandwidth`, `register-pressure`
- Repositories: 1

Also known as: When rows are too large for registers, design for re-reading from smem/GMEM (reload) instead of spilling; diagnose spills with NCU

## Cases

### [Dao-AILab/quack](../../analyses/Dao-AILab__quack.md)

- Evidence: [media/2025-07-10-membound-sol.md · Hardware-aware load & store strategy / Memory throughput](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md)
- Use in training: If throughput drops sharply as kernel input size grows, suspect spills first (ncu local memory)
- Pitfalls: Spills write to local memory (HBM), crippling memory-bound kernels - check STL/LDL in SASS

```
Sometimes, we can reload inputs from GMEM/SMEM to registers to relieve the register usage, and prevent unnecessary register spilling.
(Liger softmax: ~3.0 -> ~2.0 TB/s from 32k to 65k, attributed to heavy register spills per NCU)
```

