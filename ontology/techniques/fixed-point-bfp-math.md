# int32 fixed-point (BFP) arithmetic with per-quantity fractional bits (FRAC) (`fixed-point-bfp-math`)

- Category: `precision`
- Bottleneck: `instruction-throughput`
- Repositories: 1

Also known as: int32 fixed-point (BFP) arithmetic with a per-quantity number of fraction bits (FRAC)

## Cases

### [paparazzi/paparazzi](../../analyses/paparazzi__paparazzi.md)

- Evidence: [sw/airborne/math/pprz_algebra_int.h · INT32_POS_FRAC / INT32_QUAT_FRAC / INT32_ANGLE_FRAC](https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/pprz_algebra_int.h)
- Use in training: When making policies and filters for FPU-less MCU deployment, verify on the same fixed-point path as the training-side sim so there is no deployment gap
- Pitfalls: Range and precision must be designed per quantity and overflow is a risk

