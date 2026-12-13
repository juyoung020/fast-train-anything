# Identify simplified dynamics coefficients by least squares on flight logs (`system-id-from-flight-logs`)

- Category: `model-reduction`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Identify simplified dynamics coefficients from flight logs via least squares

## Cases

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- Evidence: [crazyflow/dynamics/utils/identification.py · identification](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/dynamics/utils/identification.py), [tests/integration/dynamics/test_identification_pipeline.py · test_identification_pipeline](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/tests/integration/dynamics/test_identification_pipeline.py)
- Use in training: Low-order dynamics fitted to real data instead of first principles make steps cheaper and shrink the sim-to-real gap.

