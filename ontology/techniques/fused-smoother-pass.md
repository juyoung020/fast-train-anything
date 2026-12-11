# 체비쇼프 한 스텝(잔차 차·Dinv 곱·방향·해 갱신)을 한 패스로 융합, 첫 스텝은 4연산을 1패스로 (`fused-smoother-pass`)

- 분류: `kernel-fusion`
- 병목: `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- 근거: [crates/filasim-core/src/mg.rs · cheb_step_fused / cheb_first_fused ("replaces fill + diag_apply + axpby + axpy")](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs), [crates/filasim-core/src/mg.rs · Level::dinv (대칭 3×3 블록을 6개로 압축 저장 — 평활기의 주 메모리 흐름이 6/9)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs)
- 학습에 쓰는 법: 메모리 대역 한계인 벡터 연산 사슬은 한 루프로 묶고, 대칭 블록은 압축 저장한다.

