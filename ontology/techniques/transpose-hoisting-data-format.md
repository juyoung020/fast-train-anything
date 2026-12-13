# AST optimization keeping NCHW<->NHWC transposes only at the boundaries of consecutive conv blocks (`transpose-hoisting-data-format`)

- Category: `memory-layout`
- Bottleneck: `memory-roundtrip`
- Repositories: 1

Also known as: AST optimization placing NCHW<->NHWC transposes only before and after runs of consecutive conv blocks

## Cases

### [djl11/ivy](../../analyses/djl11__ivy.md)

- Evidence: [ivy/tracer/graph_optimizer.py · DataFormatCheck / DataFormatApply](https://github.com/djl11/ivy/blob/82b4d67c8d8af9af7ace1d7a02bac9770b50628e/ivy/tracer/graph_optimizer.py)
- Use in training: For CNN policies ported across frameworks, push per-layer transposes to block boundaries to reduce memory round trips.
- Pitfalls: Activation list hardcoded to relu and sigmoid

