# Represent weight groups (in_group 8) as sums of M codebook entries, codes optimized by beam search (weight MSE or XᵀX-weighted activation MSE) (`additive-codebook-quantization`)

- Category: `quantization`
- Bottleneck: `memory-bandwidth`, `memory-capacity`
- Repositories: 1

Also known as: Represent a weight group (in_group 8) as a sum of M codebook entries and optimize codes by beam search (weight MSE or XᵀX-weighted activation MSE)

## Cases

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- Evidence: [src/aq.py · QuantizedWeight / init_aq_kmeans](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py), [src/beam_search_xtx.py · beam_search_optimal_codes](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py)
- Use in training: When extreme low-bit compression is needed, choose codes with multi-codebook vector quantization instead of scalar and an activation-weighted objective (XᵀX)
- Pitfalls: 1x16 (65536-entry codebook) has good accuracy but is slow at decode because the codebook does not fit in cache, 2x8 fits in shared memory and is fast

