# 행 분산 키 큰 행렬의 TSQR(로컬 QR → R 블록 log2(P) 단계 트리 병합) 후 n×n 작은 SVD로 POD (`tsqr-tree-reduction`)

- 분류: `parallelism-data`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- 근거: [pyLOM/vmmath/src/qr.c · stsqr / dtsqr (nlevels = log2(next_power), MPI_Send/MPI_Recv of R)](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/vmmath/src/qr.c), [pyLOM/vmmath/src/svd.c · dtsqr_svd](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/vmmath/src/svd.c)
- 학습에 쓰는 법: 롤아웃·스냅샷 행렬(상태 차원 ≫ 샘플 수)의 PCA/POD를 다중 노드에서 n×n R만 주고받아 통신량을 스냅샷 수 제곱으로 묶는다
- 함정: 각 랭크의 행 수 ≥ 열 수(스냅샷 수)여야 한다(wrapper 문서 명시)

```
// Algorithm 1 parallel QR decomposition
info = stsqr(Qi,R,Ai,m,n);
// Algorithm 2 from Sayadi and Schmid (2016) - Ui, S and VT
info = ssvd(Ur,S,VT,R,n,n);
// Compute Ui = Qi x Ur
smatmul(Ui,Qi,Ur,m,n,n);
```

