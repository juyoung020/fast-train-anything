# 기울기를 SVD 상위 r 특이벡터로 투영해 옵티마이저 상태를 저랭크 공간에서 유지, update_proj_gap 마다 부분공간 갱신 (`gradient-lowrank-projection`)

- 분류: `optimizer-design`
- 병목: `memory-capacity`, `optimizer-state-memory`
- 사용 저장소: 1개

## 사례

### [jiaweizzhao/GaLore](../../analyses/jiaweizzhao__GaLore.md)

- 근거: [galore_torch/galore_projector.py · GaLoreProjector.project / project_back / get_orthogonal_matrix](https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/galore_torch/galore_projector.py), [galore_torch/adamw.py · AdamW.step](https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/galore_torch/adamw.py)
- 학습에 쓰는 법: 전체 파라미터 학습이 필요하지만 Adam 상태 메모리가 부족할 때 쓴다
- 함정: 더 작은 쪽 차원으로 투영(행≥열이면 오른쪽) — 상태 크기 min(m,n)×r
- 함정: SVD 는 fp32 로 올려 계산 후 원래 dtype 으로 — 큰 층에선 갱신 주기마다 비쌈(기본 200 스텝)
- 함정: 부분공간이 바뀌면 이전 모멘트가 새 좌표와 어긋남(구현은 그대로 유지)

```
if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
    self.ortho_matrix = self.get_orthogonal_matrix(full_rank_grad, self.rank, type='right')
low_rank_grad = torch.matmul(full_rank_grad, self.ortho_matrix.t())
...
U, s, Vh = torch.linalg.svd(matrix, full_matrices = False)
B = Vh[:rank, :]
```

