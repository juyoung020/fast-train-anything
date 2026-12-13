# Cache-friendly panel (tiled) inverse preserves the original dot-product and column dependency order for bit-identical results (`tiled-inverse-bit-identical`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`
- Repositories: 1

Also known as: Cache-friendly panel (tiled) inverse preserves the original dot-product and column-dependency order, producing bit-identical results

## Cases

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- Evidence: [crates/activeset/src/dense.rs · inverse_panels / tiled_inverse_preserves_each_column_at_partial_panel_boundaries](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/activeset/src/dense.rs)
- Use in training: Improve cache efficiency with blocking while preserving operation order so results can be bit-compared with the existing ones.

