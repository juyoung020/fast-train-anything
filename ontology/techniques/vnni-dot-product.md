# VNNI(vpdpbusd) 한 명령으로 u8xs8 4개 곱합 누산 — 3명령 시퀀스 대체 (`vnni-dot-product`)

- 분류: `quantization`
- 병목: `instruction-throughput`
- 사용 저장소: 1개

## 사례

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- 근거: [chap8/ex1/dotprod_vnni.s · dotprod_vnni](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap8/ex1/dotprod_vnni.s), [chap8/ex1/dotprod_novnni.s · dotprod_novnni](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap8/ex1/dotprod_novnni.s)
- 학습에 쓰는 법: INT8 양자화 정책 추론을 CPU에서 돌릴 때 내적 핵심
- 함정: u8 x s8 비대칭 — 활성은 0점 이동해 u8로

