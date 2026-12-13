# Pack n-bit integer weights into int8/16/32/64 containers with mask, shift, OR (`lowbit-int32-bitpack`)

- Category: `memory-saving`
- Bottleneck: `host-sync`, `memory-capacity`
- Repositories: 1

Also known as: Pack n-bit integer weights into int8/16/32/64 containers via mask·shift·OR (n_pack=container bits/n); unpack with left shift then arithmetic right shift

## Cases

### [intel/neural-compressor](../../analyses/intel__neural-compressor.md)

- Evidence: [neural_compressor/torch/algorithms/weight_only/modules.py · INCWeightOnlyLinear.pack_tensor_with_torch](https://github.com/intel/neural-compressor/blob/cc9be954feee38da6eb022eeff715755cf3dbe11/neural_compressor/torch/algorithms/weight_only/modules.py)
- Use in training: Storage format for low-bit checkpoints/policy weights. But pack in one shot like (W.view(-1,n_pack) << shifts).sum(-1)
- Pitfalls: accelerator.synchronize() inside a double Python loop stalls the device per column — packing should be one vectorized shift/sum
- Pitfalls: Signed unpacking sign-extends via left shift then arithmetic right shift

```
for j in range(packed_tensor.shape[1]):
    tmp = raw_tensor[:, start:end].type(self.compression_dtype)
    tmp &= mask
    for e in range(tmp.shape[1]):
        tmp[:, e] = tmp[:, e] << (self.bits * e)
        packed_tensor[:, j] |= tmp[:, e]
        accelerator.synchronize()     # device sync per element column
```

