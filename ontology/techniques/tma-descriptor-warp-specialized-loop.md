# Triton TensorDescriptor(TMA) 로드/스토어 + warp_specialize K 루프 + 설정 사전 가지치기 (`tma-descriptor-warp-specialized-loop`)

- 분류: `async-pipelining`
- 병목: `memory-bandwidth`, `tensor-core-underuse`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- 근거: [emerging_optimizers/triton_kernels/syrk.py · matmul_tma_set_block_size_hook](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/triton_kernels/syrk.py), [emerging_optimizers/triton_kernels/syrk.py · prune_invalid_configs](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/triton_kernels/syrk.py)
- 학습에 쓰는 법: Hopper 이상에서 Triton 커널이 TMA 비동기 복사와 생산자/소비자 워프 분리를 쓰도록 해 메모리 대기를 숨긴다.
- 함정: 디스크립터 block_shape 는 autotune pre_hook 에서 타일 크기에 맞춰 설정해야 함
- 함정: tl.assume(pid_m >= 0) 같은 컴파일러 힌트로 인덱스 계산 단순화

```
for tm in (64, 128, 256) for tn in (64, 128, 256) for tk in (64, 128, 256)
for gm in (2, 4, 8) for nw in (4, 8) for ns in (2, 3, 4)
nargs["a_desc"].block_shape = [TILE_K, TILE_M] if TRANS else [TILE_M, TILE_K]
```

