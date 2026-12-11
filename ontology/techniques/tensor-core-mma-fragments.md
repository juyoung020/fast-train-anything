# ldmatrix(LDSM) 로 공유메모리→레지스터 조각 적재 후 mma.sync(16x8x16) (`tensor-core-mma-fragments`)

- 분류: `tensor-cores`
- 병목: `instruction-throughput`, `tensor-core-underuse`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [examples/cute/tutorial/sgemm_sm80.cu · SM75_U32x4_LDSM_N / SM80_16x8x16_F16F16F16F16_TN](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/sgemm_sm80.cu)
- 학습에 쓰는 법: Ampere/Ada(RTX 30·40) 에선 wgmma 가 없으므로 cp.async + ldmatrix + mma.sync 가 텐서코어 최상 경로
- 함정: ldmatrix 의 스레드-원소 매핑과 mma 조각 레이아웃을 맞춰야 함(CuTe 가 자동 계산)

```
TiledCopy copyA = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, half_t>{}, ...);
TiledMMA mmaC = make_tiled_mma(SM80_16x8x16_F16F16F16F16_TN{}, ...);
Copy_Atom<SM75_U32x4_LDSM_N, half_t> s2r_atom_A;
```

