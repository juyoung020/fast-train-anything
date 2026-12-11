# 에필로그(TMEM→레지스터→smem→TMA store)를 다음 타일 메인루프와 파이프라인 (`epilogue-pipelining`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `latency-bound`, `memory-bandwidth`, `tensor-core-underuse`
- 사용 저장소: 2개

다른 이름: 누산기를 epi_tile 조각으로 나눠 SMEM 슬롯 2개에 번갈아 쓰고 TMA 로 GMEM 에 비동기 저장, 이전 슬롯 저장 완료만 기다림(wait_smem_to_gmem(1)) / 에필로그(TMEM→레지스터→smem→TMA store)를 다음 타일 메인루프와 파이프라인

## 사례

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- 근거: [kernels/gemm/educational_b200/level_08.cu · Level 08 epilogue pipelining](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/level_08.cu)
- 효과: claim: 731 → 1050 TFLOPs; source: kernels/gemm/educational_b200/README.md; conditions: B200 4096^3, Level 07→08
- 학습에 쓰는 법: 결과 쓰기(후처리)를 다음 작업 계산 뒤로 숨겨 텐서코어 유휴 제거

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- 근거: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py · compute_context._acc_scope](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py)
- 학습에 쓰는 법: 출력이 큰 커널(GEMM·attention)에서 에필로그 저장을 다음 조각 변환과 겹친다
- 함정: 출력 SMEM 스위즐(find_swizzle)과 타일링 변환을 맞춰야 TMA 저장이 뱅크 충돌 없이

```
slot = (epi_mi * (tile_n // epi_tile_n) + epi_ni) % 2
plgpu.wait_smem_to_gmem(1, wait_read_only=True)
out_smem[wg_idx, slot] = acc[epi_m_slice, epi_n_slice]
plgpu.commit_smem()
plgpu.copy_smem_to_gmem(out_smem.at[wg_idx, slot], out_gmem.at[...])
```

