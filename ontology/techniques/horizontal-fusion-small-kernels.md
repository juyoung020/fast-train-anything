# 서로 독립인 작은 커널 여러 개(옵티마이저 갱신 등)를 하나로 묶어 발사 오버헤드 제거(인자 수 상한) (`horizontal-fusion-small-kernels`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openxla/xla](../../analyses/openxla__xla.md)

- 근거: [xla/backends/gpu/hlo/transforms/fusion/horizontal_fusion.cc · Maximum total kernel arguments (deduplicated inputs + outputs)](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/transforms/fusion/horizontal_fusion.cc)
- 학습에 쓰는 법: 파라미터 텐서마다 따로 도는 Adam 갱신을 multi-tensor 하나로 묶는 것과 같은 원리
- 함정: 커널 인자 총량 제한(CUDA 파라미터 크기) 때문에 묶음 크기 상한

