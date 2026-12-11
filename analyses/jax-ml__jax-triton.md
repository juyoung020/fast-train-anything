# jax-ml/jax-triton — Triton 커널을 JAX 에서 호출

커밋 `7ce90968589e0a6ff0ce1dfe6a760299704cf262`. Pallas GPU 요령은 jax 저장소 문서·예제를 URL 근거로 연결(`ref__pallas-mosaic-gpu.md`).

## 기법
1. **사용자 정의 호출 안 런타임 자동 튜닝** (`runtime-autotune-in-custom-call`) — `triton_lib.py`: 설정별 커널을 `TritonAutotunedKernelCall` 하나로 묶어 첫 실행 때 선택. 별칭 버퍼는 크기와 함께 넘겨 측정 중 복원. 사용자 metaparams 와 충돌하는 설정은 내리기 시점에 제거.
2. **XLA FFI 무복사 연결** (`zero-copy-framework-interop`) — `ffi_lowering(..., operand_output_aliases=...)`, `cost_estimate_json` 으로 스케줄러에 비용 전달.
3~7. Pallas Mosaic GPU(참조 문서): 다중 버퍼(`multistage-async-copy-pipeline`), WGMMA 1개 비행 유지(`wgmma-async-warpgroup-mma`), 워프 특화(`warp-specialized-pingpong`), 메모리 스레드 레지스터 40(`producer-warpgroup-register-split`), 뱀 순회(`l2-tile-rasterization-swizzle`), 이중 버퍼 에필로그 TMA 저장(`double-buffered-epilogue-store`).

## 반면교사
- 제자리 갱신 커널 튜닝 시 별칭 복원 없으면 결과 오염.
- delay_release 누락 → 조용한 데이터 경쟁.

## 출처
- https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/jax_triton/triton_lib.py
- https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py
- https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md
