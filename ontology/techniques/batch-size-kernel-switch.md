# 배치가 작으면 압축 가중치에서 바로 matvec, 크면(학습·프리필) 한 번 역양자화 후 cuBLAS matmul 로 런타임 자동 전환 (`batch-size-kernel-switch`)

- 분류: `algo-selection`
- 병목: `compute-bound`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- 근거: [inference_lib/src/aqlm/inference_kernels/kernel_selector.py · get_forward_pass_kernel](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/kernel_selector.py)
- 학습에 쓰는 법: 롤아웃(배치 작음)과 학습 업데이트(배치 큼)에서 같은 저비트 가중치를 다른 커널 경로로 쓴다
- 함정: optimize_for_training 컨텍스트는 폐기, 런타임 자동 선택으로 바뀜

```
) == (False, "cuda", 1, 65536, 1) and in_group_size in [8, 16]:
    return torch.ops.aqlm.code1x16_matmat
) == (True, "cuda", 1, 65536, 1) and in_group_size in [8, 16]:
    return torch.ops.aqlm.code1x16_matmat_dequant
```

