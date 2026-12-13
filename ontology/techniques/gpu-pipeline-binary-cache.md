# Save Vulkan SPIR-V and driver pipeline caches to files to remove cold starts (strict invalidation) (`gpu-pipeline-binary-cache`)

- Category: `jit-compilation`
- Bottleneck: `recompilation`, `tail-latency`
- Repositories: 1

Also known as: Save the Vulkan SPIR-V and driver pipeline cache to a file to remove cold start (strict invalidation)

## Cases

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- Evidence: [docs/developer-guide/vulkan-pipeline-cache.md · PipelineCache](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/vulkan-pipeline-cache.md)
- Use in training: Keep a binary cache on disk so shader/kernel runtime-compile cost is removed from first-episode latency
- Pitfalls: The cache is strictly rejected when shader, platform, GPU or driver changes, and load failure is treated as a cache miss

```
persistent cache file
  ncnn cache header
  spir-v cache section
  vulkan pipeline cache blob
```

