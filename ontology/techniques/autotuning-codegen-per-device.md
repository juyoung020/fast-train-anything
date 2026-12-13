# Generate kernel candidates (tile, group size) with TVM, measure on the target device, ship per-device/per-model results (kcfg.ini, kernels.cc) (`autotuning-codegen-per-device`)

- Category: `autotuning`
- Bottleneck: `developer-time`, `instruction-throughput`
- Repositories: 1

Also known as: Generate kernel candidates (tile and group sizes) with TVM, measure them on the target device, and save and deploy per-device/per-model results (kcfg.ini, kernels.cc)

## Cases

### [microsoft/T-MAC](../../analyses/microsoft__T-MAC.md)

- Evidence: [deploy/compile.py · kernel compilation and tuning](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/deploy/compile.py), [deploy/tuned/aarch64-llama-2-7b-4bit/kcfg.ini · tuned-result config](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/deploy/tuned/aarch64-llama-2-7b-4bit/kcfg.ini), [docs/codegen.md · code-generation docs](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/docs/codegen.md)
- Use in training: Deploy a kernel configuration tuned once on the target edge device together with the model

