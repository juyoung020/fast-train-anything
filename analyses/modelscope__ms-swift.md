# modelscope/ms-swift

## Overview
ModelScope's integrated fine-tuning and RLHF framework. It has almost no kernels of its own and integrates the speed techniques of ring-flash-attention, verl and TransformerEngine. What is worth seeing on the training-loop side is packing, sequence parallelism, activation offloading and LISA.

## Speed claims
No systematic numbers in the README (mostly the range of supported models). speed_claims left empty.

## Techniques
- **Multi-process binpack packing**: `binpacking.to_constant_volume` per 1000 items, worker processes in parallel. Preprocessing time is divided by the core count. [packing.py](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/dataset/packing.py)
- **Ulysses all-to-all SP**: sequence split → head split all-to-all, and backward is the same all-to-all with the axes swapped. Multiples beyond the head-count limit use a ring. [ulysses.py](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/ulysses.py)
- **zigzag ring attention**: balances causal load with front and back half blocks, `out -= sigmoid(block_lse-lse)*(out-block_out)`, exponent-free stable accumulation of `lse -= logsigmoid(lse-block_lse)`, KV send/receive overlapped with compute. [zigzag_ring_attn.py](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/zigzag_ring_attn.py)
- **Double-buffered group activation offloading**: dedicated d2h and h2d streams, a group is offloaded in bulk one group late at group commit, prefetched one group ahead in backward, and tensors sharing storage are copied once. [activation_cpu_offload.py](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/activation_cpu_offload.py)
- **LISA**: only n random layers have requires_grad every fixed number of steps. [lisa.py](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/lisa.py)

## Verification
Unit tests for zigzag ring attention (tests/sequence_parallel/test_zigzag_ring_attn.py) and packing tests exist. No performance benchmark in the repository.

## Anti-patterns
- The synchronous offload handler copies on the compute stream and blocks computation: use the asynchronous double-buffered version.
- LISA gives no memory gain unless the optimizer state is built for the active layers.

## Sources
- https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/dataset/packing.py
- https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/ulysses.py
- https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/zigzag_ring_attn.py
- https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/activation_cpu_offload.py
- https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/lisa.py
