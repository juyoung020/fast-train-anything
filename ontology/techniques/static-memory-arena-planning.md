# Minimize arena size with greedy first-fit interval placement by buffer lifetime, sizes descending (`static-memory-arena-planning`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`, `memory-roundtrip`
- Repositories: 4

Also known as: At export, assign shared objects by tensor lifetime interval (closest size) and then fix offsets / Before execution, place all intermediate tensor offsets in one arena by lifetime (deferred allocation) / Memory schedule and peak computation based on the whole network topology (in-place ops share the same buffer index) / Minimize arena size with buffer lifetime intervals + descending-size greedy first-fit gap placement

## Cases

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- Evidence: [source/core/BufferAllocator.cpp · DeferBufferAllocator::compute / apply / fuse_to_left](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/core/BufferAllocator.cpp)
- Use in training: Instead of allocating temp buffers every training step, fix arena offsets once via lifetime analysis
- Pitfalls: Offsets must be recomputed when shapes change (resize); replanning cost with dynamic shapes

```
auto chunk = mHead;
while (chunk) {
    chunk->offset = mTotalSize;
    visiChildren(chunk);
    mTotalSize += chunk->size;
    chunk = chunk->right;
}
return apply();   // realloc once, then assign base+offset to each tensor
```

### [mit-han-lab/tinyengine](../../analyses/mit-han-lab__tinyengine.md)

- Evidence: [code_generator/GeneralMemoryScheduler.py · GeneralMemoryScheduler.allocateMemory](https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/GeneralMemoryScheduler.py)
- Use in training: Place all buffers of a step at code-generation time and print the peak memory in advance

```
# assign the same graph index for inplace operations
self.peakmem = (
    self.allocator.get_peak() + self.buffers["im2col"] + self.buffers["kernel"]
)
```

### [pytorch/executorch](../../analyses/pytorch__executorch.md)

- Evidence: [exir/memory_planning.py · greedy / pick_shared_obj](https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/exir/memory_planning.py)
- Use in training: Export a fixed-shape training step and decide all intermediate-buffer offsets at compile time
- Pitfalls: Linear search (TODO comment) - planning time grows with thousands of tensors
- Pitfalls: Planning is possible with memory regions (SRAM/DRAM, etc.) separated by mem_id

```
for sobj in shared_objects:
    if spec.lifetime[0] > sobj.last_used_index:        # reuse candidate if lifetimes do not overlap
        if picked is None or _size_abs_dif(sobj, spec) < _size_abs_dif(picked, spec):
            picked = sobj
            sobj.last_used_index = spec.lifetime[1]
            sobj.size = max(sobj.size, spec.allocated_memory)
```

### [tensorflow/tflite-micro](../../analyses/tensorflow__tflite-micro.md)

- Evidence: [tensorflow/lite/micro/memory_planner/greedy_memory_planner.cc · GreedyMemoryPlanner::CalculateOffsetsIfNeeded](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/memory_planner/greedy_memory_planner.cc), [tensorflow/lite/micro/memory_planner/greedy_memory_planner.h · GreedyMemoryPlanner](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/memory_planner/greedy_memory_planner.h)
- Use in training: Analyze the lifetimes of a GPU training step's temporary buffers once and fix them as offsets inside one big buffer, with 0 allocation every step
- Pitfalls: The sort is naive so planning time grows with hundreds of buffers (comment)
- Pitfalls: Optimal placement is NP-complete - greedy is an approximation

```
//  - The buffers are sorted in descending order of size.
//  - The largest buffer is placed at offset zero.
//  - The other buffers that need to be in memory at the same time are found.
//  - The first gap between simultaneously active buffers that the current
//    buffer fits into will be used.
//  - If no large-enough gap is found, place after the last simultaneously active buffer.
```

