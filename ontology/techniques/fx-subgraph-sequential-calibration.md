# Trace the model with torch.fx and split into subgraphs at sequential-target module boundaries (`fx-subgraph-sequential-calibration`)

- Category: `memory-saving`
- Bottleneck: `developer-time`, `memory-capacity`
- Repositories: 1

Also known as: Trace the model with torch.fx and split into subgraphs at 'sequential target' module boundaries, calibrating and compressing one subgraph at a time and passing only the output to the next (untraceable code is auto-wrapped via AST)

## Cases

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- Evidence: [src/llmcompressor/pipelines/sequential/helpers.py · trace_subgraphs / Subgraph](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/pipelines/sequential/helpers.py), [src/llmcompressor/pipelines/sequential/ast_utils/auto_wrapper.py · AutoWrapper](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/pipelines/sequential/ast_utils/auto_wrapper.py)
- Use in training: Automate layer-wise streaming calibration and distillation by graph tracing without knowing the model structure
- Pitfalls: OOM inside a subgraph is handled with handle_sequential_oom

