# Map then Import when input memory origin matches the backend import flags; create a copy workload only otherwise (`input-memory-import-zero-copy`)

- Category: `gpu-residency`
- Bottleneck: `memory-roundtrip`, `preprocessing-cost`
- Repositories: 1

Also known as: If the input memory source matches backend import flags, Map then Import; only otherwise create a copy workload

## Cases

### [ARM-software/armnn](../../analyses/ARM-software__armnn.md)

- Evidence: [src/armnn/LoadedNetwork.cpp · LoadedNetwork::EnqueueInput](https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/LoadedNetwork.cpp)
- Use in training: Receive camera/sim input as DmaBuf etc. and pass to the GPU backend without copying
- Pitfalls: Throws on import failure - the user must provide buffers meeting alignment requirements

```
if (CheckFlag(importFlags, m_NetworkProperties.m_InputSource)) {
    needMemCopy = false;
    void* mem = tensorHandle->Map(false);
    if (outputTensorHandle->Import(mem, m_NetworkProperties.m_InputSource)) {
        tensorHandle->Unmap();
        return; // No need for a workload since the import has been done.
```

