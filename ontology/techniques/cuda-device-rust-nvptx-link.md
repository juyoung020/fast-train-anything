# Experimental cuda-device: no_std Rust device functions via rustc --target=nvptx64-nvidia-cuda to PTX → ptxas cubin (`cuda-device-rust-nvptx-link`)

- Category: `codegen`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: experimental cuda-device: no_std Rust device functions compiled with rustc --target=nvptx64-nvidia-cuda to PTX→ptxas cubin, linked with nvcc kernel wrapper via --device-link (app keeps launch parameters)

## Cases

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/cuda.rs · build_device](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/cuda.rs), [examples/cuda-host/device.rs · rust_scale_cell](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/examples/cuda-host/device.rs)
- Use in training: Path for writing parts of a kernel in Rust and linking into the existing CUDA launch structure (reference)
- Pitfalls: not covered by auto-port or record/replay — device code is written by hand explicitly
- Pitfalls: CUDA apps auto-port host functions only

