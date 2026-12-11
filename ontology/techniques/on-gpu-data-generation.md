# 학습 샘플(PDE 해)을 Warp 커널로 GPU에서 즉석 생성 — 디스크 I/O·CPU 전처리 없음 (`on-gpu-data-generation`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `pcie-transfer`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [NVIDIA/physicsnemo](../../analyses/NVIDIA__physicsnemo.md)

- 근거: [physicsnemo/datapipes/benchmarks/darcy.py · Darcy2D.generate_batch](https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/datapipes/benchmarks/darcy.py)
- 학습에 쓰는 법: 대리모델 학습에서 데이터 생성 시뮬을 같은 GPU에 두고 배치 단위로 바로 텐서 공급
- 함정: 수렴 검사마다 inf_residual.numpy() 로 호스트 동기화 — iterations_per_convergence_check 로 빈도 줄임

```
for color in (0, 1):
    wp.launch(kernel=darcy_mgrid_rbsor_batched_2d, dim=multigrid_dim, inputs=[..., color, omega])
```

