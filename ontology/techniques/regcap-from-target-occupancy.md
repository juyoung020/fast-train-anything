# Compute register cap from target block count and set it in -maxrregcount and __launch_bounds__ (`regcap-from-target-occupancy`)

- Category: `registers-occupancy`
- Bottleneck: `low-occupancy`, `register-pressure`
- Repositories: 1

Also known as: Compute the register cap from the target block count and bake it into -maxrregcount and __launch_bounds__

## Cases

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- Evidence: [src/mw/cuda_exec.cpp · compileCode (max_registers = 65536 / numThreads / numBlocksPerSM)](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cuda_exec.cpp)
- Use in training: Set the register budget by formula so one kernel meets the occupancy target (e.g., 256 threads x k blocks per SM)
- Pitfalls: A low cap causes local-memory spills - several configurations are precompiled and chosen per node (MADRONA_MWGPU_EXEC_CONFIG_FILE)

```
uint32_t max_registers = 65536 / cfg.numThreads / cfg.numBlocksPerSM;
max_registers -= max_registers % 8;            // allocated in units of 8
max_registers = max_registers > 255 ? 255 : max_registers;
postfix += "__launch_bounds__(" + numThreads + ", " + numBlocksPerSM + ")";
```

