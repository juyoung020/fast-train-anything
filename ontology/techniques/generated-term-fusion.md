# 방정식 항 튜플(시간+대류+확산…)을 생성 함수로 컴파일 타임에 펼쳐 셀당 커널 하나로 조립 (`generated-term-fusion`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- 근거: [src/Discretise/Discretise_2_generated_distretisation.jl · _discretise_vector_model! (@kernel), _scheme!, _kernel_model](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Discretise/Discretise_2_generated_distretisation.jl)
- 학습에 쓰는 법: 보상·관측·물리 항을 항 목록으로 받아 컴파일 타임에 펼친 커널 하나로 계산해 항마다 커널을 띄우지 않는다.
- 함정: 커널 인자는 값 복사 — 메시 전체가 아니라 필요한 열(face_gDiff)만 넘기도록 경량 사본(_kernel_field)

```
# Kernel arguments are copied by value into per-thread local memory, so terms, sources and fields
# reach the discretise kernels without their mesh
ac, an = _scheme!(terms, nzval0, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)
```

