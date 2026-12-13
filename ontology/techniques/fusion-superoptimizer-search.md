# Enumerate three-level kernel/block/thread graphs (μGraph) to find mathematically equivalent fused kernels, verified by probabilistic equivalence checks (`fusion-superoptimizer-search`)

- Category: `codegen`
- Bottleneck: `developer-time`, `memory-roundtrip`
- Repositories: 1

Also known as: Enumerate three-level (kernel, block, thread) graphs (muGraph) to search for mathematically equivalent fused kernels, verified by probabilistic equivalence checking

## Cases

### [mirage-project/mirage](../../analyses/mirage-project__mirage.md)

- Evidence: [src/search/search.cc · KernelGraphGenerator](https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/src/search/search.cc)
- Use in training: Automatically find fusions humans would not think of (e.g., RMSNorm+Linear) and apply them to training hotspots
- Pitfalls: The search space is large, so it is applied to small subgraphs (attention, norm+linear)

