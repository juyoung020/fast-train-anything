# Dynamically int8-quantize LHS activations per row while packing into the kernel block layout (kai_lhs_quant_pack_qai8dxp_f32) (`quantize-during-pack`)

- Category: `quantization`
- Bottleneck: `memory-roundtrip`, `preprocessing-cost`
- Repositories: 1

Also known as: Dynamically quantize the LHS (activations) per row to int8 while packing into the kernel block layout (kai_lhs_quant_pack_qai8dxp_f32), storing row scale/offset in the packed buffer

## Cases

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- Evidence: [kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.c · kai_run_lhs_quant_pack_qai8dxp_f32](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.c)
- Use in training: Combine quantization and reordering into a single memory pass, halving preprocessing cost

