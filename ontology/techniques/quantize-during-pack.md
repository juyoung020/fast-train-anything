# LHS(활성) 를 행마다 동적 int8 양자화하면서 동시에 커널용 블록 배치로 패킹(kai_lhs_quant_pack_qai8dxp_f32) (`quantize-during-pack`)

- 분류: `quantization`
- 병목: `memory-roundtrip`, `preprocessing-cost`
- 사용 저장소: 1개

다른 이름: LHS(활성) 를 행마다 동적 int8 양자화하면서 동시에 커널용 블록 배치로 패킹(kai_lhs_quant_pack_qai8dxp_f32), 행 스케일·오프셋을 패킹 버퍼에 같이 저장

## 사례

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- 근거: [kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.c · kai_run_lhs_quant_pack_qai8dxp_f32](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.c)
- 학습에 쓰는 법: 양자화·재배치를 한 번의 메모리 통과로 묶어 전처리 비용 절반

