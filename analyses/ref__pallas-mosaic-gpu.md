# 참고 문서: Pallas (Mosaic GPU / TPU) 파이프라이닝·행렬곱 가이드

출처(jax 커밋 `dc95f7f19a5a3d8d1e032f4628a35fa15ac13439`):
- https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md
- https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/tpu/matmul.md
- https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py

## 요점
- **emit_pipeline**: GMEM↔SMEM 비동기 복사와 텐서코어 계산 겹치기. `max_concurrent_steps` 2 는 SMEM 을 아껴 점유율↑(ALU 중심 커널), 4~6 은 메모리 활용↑. 자동 튜닝 권장.
- **delay_release**: 버퍼 재사용을 N 반복 늦춤. `wgmma_wait(1)` 과 함께 써서 WGMMA 1개를 항상 비행 중으로(텐서코어 파이프라인 비우지 않음). 빠뜨리면 조용한 데이터 경쟁.
- **wgmma 피연산자 형식**: `TilingTransform((8, swizzle_elems))` + `SwizzleTransform(swizzle)`, `find_swizzle(tile_k*bytes*8)`.
- **plgpu.ACC**: 레지스터 상주 누산기. 워프 특화에선 계산 스레드의 `compute_context` 안에서만 만들어야 메모리 스레드 레지스터 낭비 없음.
- **memory_registers=40**: 메모리 스레드 레지스터, 나머지는 계산 스레드 균등 분배. 스필 보이면 조정.
- **Hopper matmul 예제**: 계산 워프그룹 2개가 RHS 열을 나눔, 클러스터 차원 M/N 선택(TMA 멀티캐스트), `planar_snake` 타일 순회, 에필로그는 epi_tile 64×64 조각을 SMEM 슬롯 2개로 번갈아 TMA 저장.
- **TPU matmul**: bf16 입력 + f32 VMEM 누산기(scratch), 마지막 K 단계에서만 다운캐스트. v5e 기준 197 TFLOP/s, 819 GB/s → 약 240 FLOP/byte 이상이어야 연산 묶임. 블록 128³ 보다 512×1024×1024 가 이용률을 크게 올림(문서 표현: 큰 행렬에서 80~90%). 융합 활성화는 이용률에 거의 영향 없음.

## 연결된 기법(기록: jax-ml__jax-triton.yaml)
multistage-async-copy-pipeline, wgmma-async-warpgroup-mma, warp-specialized-pingpong, producer-warpgroup-register-split, l2-tile-rasterization-swizzle, double-buffered-epilogue-store
