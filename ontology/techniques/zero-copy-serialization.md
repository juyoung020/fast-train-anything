# Serialize most tensors as raw bytes (memoryview) without pickle (`zero-copy-serialization`)

- Category: `postprocessing-reduction`
- Bottleneck: `memory-roundtrip`, `serialization`
- Repositories: 1

## Cases

### [meta-pytorch/torchsnapshot](../../analyses/meta-pytorch__torchsnapshot.md)

- Evidence: [torchsnapshot/serialization.py · tensor serialization](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/serialization.py), [torchsnapshot/memoryview_stream.py · MemoryviewStream](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/memoryview_stream.py)
- Use in training: For checkpoint and replay storage, use raw bytes + a metadata manifest instead of torch.save (pickle)

