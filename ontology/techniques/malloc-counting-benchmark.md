# Implement google-benchmark MemoryManager with glibc mallinfo2 to report allocation count and bytes per benchmark (`malloc-counting-benchmark`)

- Category: `measurement`
- Bottleneck: `memory-roundtrip`
- Repositories: 1

Also known as: Implement the google-benchmark MemoryManager with glibc mallinfo2 to report allocation counts and bytes per benchmark

## Cases

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- Evidence: [tools/performance/fixture_memory_yes.cc · GlibcMemoryManager (num_allocs, total_allocated_bytes, net_heap_growth = uordblks difference)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/tools/performance/fixture_memory_yes.cc)
- Use in training: Print allocation counts in the same table as time to see right away whether "allocation is the reason it is slow".
- Pitfalls: max_bytes_used is not collected (0)

