# Score encoding quality by design-vector imputation ratio and distance correlation (`imputation-ratio-encoding-metric`)

- Category: `problem-structure`
- Bottleneck: `iteration-count`, `sample-efficiency`
- Repositories: 1

Also known as: Score encoding quality by design-vector waste (imputation ratio) and distance correlation

## Cases

### [jbussemaker/adsg-core](../../analyses/jbussemaker__adsg-core.md)

- Evidence: [adsg_core/optimization/assign_enc/selector.py · EncoderSelector._get_imp_ratio](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/selector.py), [adsg_core/optimization/assign_enc/encoding.py · Encoder.with_early_detect_high_imp_ratio](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/encoding.py)
- Use in training: In hierarchical/conditional action spaces, use the invalid-action ratio (=imputation ratio) as a metric and pick low-ratio encodings for sample efficiency.
- Pitfalls: A high imputation ratio makes the optimizer evaluate the same architecture repeatedly, wasting eval budget (hence the early DetectedHighImpRatio exception to drop candidates fast)

