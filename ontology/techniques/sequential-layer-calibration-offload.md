# Layer-by-layer calibration with layer input/output caches as disk-backed sequences (DiskBackedLayerOutputSequence), finished layers offloaded to disk (`sequential-layer-calibration-offload`)

- Category: `memory-saving`
- Bottleneck: `correctness-risk`, `memory-capacity`
- Repositories: 2

Also known as: Calibrate one layer at a time on GPU; first-layer inputs captured by Catcher, compressed layer outputs feed the next layer (rest on CPU) / Layer-wise calibration with layer input/output caches as a disk-backed sequence (DiskBackedLayerOutputSequence), finished layers offloaded to disk

## Cases

### [IST-DASLab/sparsegpt](../../analyses/IST-DASLab__sparsegpt.md)

- Evidence: [opt.py · opt_sequential (Catcher, register_forward_hook, inps/outs swap)](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py)
- Use in training: Handle calibration/distillation of models larger than one GPU's memory via layer-wise streaming
- Pitfalls: must re-run forward after compression to build outs so the next layer compensates accumulated error (don't use pre-compression outputs)

```
layers[0] = Catcher(layers[0])
for i in range(len(layers)):
    layer = layers[i].to(dev)
    ... handles.append(subset[name].register_forward_hook(add_batch(name)))
    layers[i] = layer.cpu(); torch.cuda.empty_cache()
    inps, outs = outs, inps
```

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- Evidence: [gptqmodel/looper/input_cache.py · DiskBackedLayerOutputSequence / DiskBackedLayerOutputWriter](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/looper/input_cache.py), [gptqmodel/looper/inflight_layer.py · InflightLayerTracker](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/looper/inflight_layer.py)
- Use in training: When calibration data exceeds GPU/RAM, stream layer outputs to disk

