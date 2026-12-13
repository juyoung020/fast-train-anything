# Assign device lists and NPU core groups (NPU_ALL, NPU_0, NPU_01 ...) per model (engine) to spread models across cores (`accelerator-core-binding`)

- Category: `multi-device`
- Bottleneck: `load-imbalance`, `lock-contention`
- Repositories: 1

Also known as: Assign device lists and NPU core groups (NPU_ALL, NPU_0, NPU_01 ...) per model (engine) to spread multiple models across cores

## Cases

### [DEEPX-AI/dx_rt](../../analyses/DEEPX-AI__dx_rt.md)

- Evidence: [lib/include/dxrt/inference_option.h · InferenceOption::BOUND_OPTION / devices](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_option.h)
- Use in training: When running several policy/perception models on a board, split cores per model to remove queue contention
- Pitfalls: If both models use NPU_ALL they compete for cores - pin latency-sensitive models to dedicated cores

```
enum BOUND_OPTION { NPU_ALL = 0, NPU_0, NPU_1, NPU_2, NPU_01, NPU_12, NPU_02 };
std::vector<int> devices = {};   // empty means all devices
uint32_t boundOption = BOUND_OPTION::NPU_ALL;
```

