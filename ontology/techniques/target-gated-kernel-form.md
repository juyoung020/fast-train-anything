# 대칭 행렬 곱을 열 누적(레지스터 24개)·행 내적 중 타깃별 실측 결과로 컴파일 시점 선택 (`target-gated-kernel-form`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`, `register-pressure`
- 사용 저장소: 1개

## 사례

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- 근거: [crates/filasim-core/src/mg.rs · KERNEL_COLUMN (cfg(target_arch = "wasm32") false / 그 외 true), apply_k32::<COLUMN>](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs)
- 효과: AVX2 열 형태 1.53×, wasm simd128 행 형태 1.26×
- 학습에 쓰는 법: 같은 커널도 SIMD 폭에 따라 최적 형태가 다르므로 const generic 으로 두 형태를 다 두고 타깃별로 고른다.
- 함정: 주석: 바꾸기 전에 두 타깃 모두 다시 측정할 것. 128비트 레인에서는 넓은 누적기가 스필된다

