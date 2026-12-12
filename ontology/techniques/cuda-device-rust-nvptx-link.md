# 실험적 cuda-device: no_std Rust 장치 함수를 rustc --target=nvptx64-nvidia-cuda 로 PTX→ptxas cubin (`cuda-device-rust-nvptx-link`)

- 분류: `codegen`
- 병목: `developer-time`
- 사용 저장소: 1개

다른 이름: 실험적 cuda-device: no_std Rust 장치 함수를 rustc --target=nvptx64-nvidia-cuda 로 PTX→ptxas cubin, nvcc 커널 래퍼와 --device-link 로 cubin 생성(런치 파라미터는 앱이 유지)

## 사례

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/cuda.rs · build_device](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/cuda.rs), [examples/cuda-host/device.rs · rust_scale_cell](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/examples/cuda-host/device.rs)
- 학습에 쓰는 법: 커널 일부를 Rust 로 쓰고 기존 CUDA 런치 구조에 링크하는 경로(참고용)
- 함정: 자동 이식·기록 재생 대상이 아님 — 장치 코드는 명시적으로 손으로
- 함정: CUDA 앱은 호스트 함수만 자동 이식

