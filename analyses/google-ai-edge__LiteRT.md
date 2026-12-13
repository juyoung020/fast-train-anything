# google-ai-edge/LiteRT analysis

## Overview
TFLite's successor. CompiledModel API (automatic accelerator selection, asynchronous, NPU dispatch), CPU=XNNPACK, GPU=ML Drift. Commit `58a2096`.

## Speed claims
No quantitative numbers in the README.

## Techniques
1. **Zero-copy for buffer requirements** (`litert/runtime/compiled_model.cc`). If size and alignment checks pass, `RegisterTensorBuffer`, and the tensor is marked `kTfLiteNonCpu` so TFLite does not allocate it. If they fail, a custom allocation (copy).
2. **Event-based asynchrony**: if the output buffer has an event, async is kept; in synchronous mode `event->Wait(-1)`.
3. **Automatic accelerator selection and dispatch**: NPU vendor dispatch libraries are loaded at run time.
4. **Read-only model view**: GPU/NPU models eliminate wasteful COW commits.
5. Buffer kinds: AHWB, DmaBuf, FastRpc, GL, OpenCL (fp16/packed/image), WebGPU, Metal.

## Use in training
Allocate the preprocessing output buffer in the inference backend's format and connect with events, eliminating CPU waits and copies.

## Sources
- https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/compiled_model.cc
- https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/cc/litert_compiled_model.h
- https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/cc/litert_tensor_buffer_types.h
- https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/README.md
