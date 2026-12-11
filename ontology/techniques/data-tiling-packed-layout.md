# matmul 피연산자를 M0×K0 / N0×K0 타일 연속 배치(pack)로 바꿔(mmt4d) 마이크로커널이 순차 vld1q 만 하도록, 레이아웃을 그래프 전체에 전파해 재포장 제거 (`data-tiling-packed-layout`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `memory-bandwidth`, `preprocessing-cost`
- 사용 저장소: 2개

다른 이름: B 를 STRIDEN×STRIDEK 정렬 패널(PanelB, 16float 정렬)로 복사·전치 포장해 커널이 연속 읽기, 상수 가중치는 사전 포장 / matmul 피연산자를 M0×K0 / N0×K0 타일 연속 배치(pack)로 바꿔(mmt4d) 마이크로커널이 순차 vld1q 만 하도록, 레이아웃을 그래프 전체에 전파해 재포장 제거

## 사례

### [iree-org/iree](../../analyses/iree-org__iree.md)

- 근거: [runtime/src/iree/builtins/ukernel/arch/arm_64/mmt4d_arm_64_base.c · iree_uk_mmt4d_tile_f32f32f32_1x8x1_to_8x8x1_arm_64](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/builtins/ukernel/arch/arm_64/mmt4d_arm_64_base.c)
- 학습에 쓰는 법: CPU 추론 워커의 정책 가중치는 시작할 때 한 번 타일 배치로 재배열해 두고 매 스텝 재배열하지 않는다
- 함정: 가중치는 컴파일 시간 상수면 한 번만 pack(전처리 비용 0), 활성값은 pack/unpack 비용이 붙으므로 연속 matmul 사이에선 레이아웃을 유지해야 이득

```
IREE_UK_UNROLL for (int i = 0; i < 2; ++i) {
  rhs[i] = vld1q_f32(rhs_ptr + 4 * i);   // N0=8 연속
}
lhs[i] = vld1q_f32(lhs_ptr + 4 * i);     // M0 연속
lhs_ptr += M0;
```

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- 근거: [onnxruntime/core/mlas/lib/sgemm.cpp · MlasSgemmCopyPackB / MlasSgemmTransposePackB / MlasGemmPackB](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/mlas/lib/sgemm.cpp)
- 학습에 쓰는 법: CPU 워커의 고정 정책 가중치는 로드 시 한 번 포장
- 함정: 매 호출 포장은 작은 M 에서 비용이 큼 — 상수 가중치는 세션 생성 시 한 번

```
float PanelA[MLAS_SGEMM_TRANSA_ROWS * MLAS_SGEMM_STRIDEK];
MLAS_DECLSPEC_ALIGN(float PanelB[MLAS_SGEMM_STRIDEN * MLAS_SGEMM_STRIDEK], 16 * sizeof(float));
MlasSgemmTransposePackBNx4<16>(&D[0], &b[0], ldb);
```

