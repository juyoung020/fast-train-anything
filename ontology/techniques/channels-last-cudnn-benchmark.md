# channels_last memory format + cudnn.benchmark (experimental toggle via env var) (`channels-last-cudnn-benchmark`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `tensor-core-underuse`
- Repositories: 2

Also known as: channels_last + cudnn.benchmark + fp16 model (only BN in fp32) / channels_last memory format + cudnn.benchmark (experimental toggles enabled via env vars)

## Cases

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- Evidence: [airbench94_muon.py · CifarNet.__init__](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- Use in training: Run conv policy nets as NHWC fp16.

```
for mod in self.modules():
    if isinstance(mod, BatchNorm): mod.float()
    else: mod.half()
```

### [llnl/professor](../../analyses/llnl__professor.md)

- Evidence: [src/professor/mltrainer.py · main (PROF_CHANNELS_LAST, PROF_CUDNN_BENCHMARK)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- Use in training: Enable channels_last and cudnn autotuning when training CNN observation encoders.
- Pitfalls: Model, inputs, and targets must all use the same memory_format to avoid conversion cost.

