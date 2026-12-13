# vllm-project/llm-compressor

## Overview
A compression tool for vLLM deployment. It combines modifier recipes (GPTQ, AWQ, SmoothQuant, SpinQuant/QuIP rotations, AutoRound, pruning) and calibrates layer by layer in a sequential pipeline. The AWQ from AutoAWQ (archived 2025-05) migrated here.

## Speed claims
No repository numbers.

## Techniques
### 1. AWQ scale search (`modifiers/transform/awq/base.py::_compute_best_scale`)
s = x_mean^r / w_mean^(1-r), normalized as s/√(max·min), with a 20-point grid of r. For each candidate, replace W←Q(W·s)/s, rerun the parent module, and take the MSE against the FP16 output. Observer statistics are reset for each candidate.

### 2. Asynchronous prefetch of offloaded intermediates (`pipelines/cache.py::iter_prefetch`)
```python
self._prefetch_stream = torch.Stream()          # a null stream would serialize
future = executor.submit(_fetch_and_record, i+1) # 1 thread
compute_stream.wait_event(event); self._record_stream(current, compute_stream)
```
Pinned memory + non_blocking + a dedicated stream + events. MPS falls back to synchronous.

### 3. Sequential calibration on fx subgraphs (`pipelines/sequential/helpers.py`)
Trace with torch.fx, cut at the boundaries of the sequential target modules, and calibrate one at a time. Untraceable code is wrapped automatically via the AST (`AutoWrapper`).

### 4. Batched candidate-evaluation kernel (`observers/grid_search.py`)
Clipping-shrink-ratio candidates in a single Triton kernel. Small groups pack several groups per program, and large groups use split + reduce.

## Use in training
- For replay/calibration buffers that do not fit on the GPU: pinned memory + a dedicated H2D stream + a 1-thread prefetch.
- Put the candidate axis inside the kernel for candidate-evaluation loops (scale and hyperparameter grids).

## Anti-patterns
If two threads share the null stream, the overlap disappears (comment).

## Sources
- https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/modifiers/transform/awq/base.py
- https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/pipelines/cache.py
- https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/pipelines/sequential/helpers.py
- https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/observers/grid_search.py
