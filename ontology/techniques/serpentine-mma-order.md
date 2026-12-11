# 워프 안 mma 타일 순회를 행마다 좌우 지그재그로(레지스터 B fragment 재사용) (`serpentine-mma-order`)

- 분류: `registers-occupancy`
- 병목: `instruction-throughput`, `register-pressure`
- 사용 저장소: 1개

## 사례

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- 근거: [src/mma/mma_async_stage3.cu · j_s = (i % 2) ? (WARP_ROW_TILES - j - 1) : j](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu)
- 학습에 쓰는 법: 레지스터 타일 외적 루프 순서를 지그재그로 바꾸는 무비용 요령
- 함정: 효과 수치 미발표 — 추정: 행 경계에서 같은 B fragment를 연달아 써 레지스터 뱅크·재적재를 줄임

```
for (size_t j = 0; j < WARP_ROW_TILES; ++j) {
    size_t j_s = (i % 2) ? (WARP_ROW_TILES - j - 1) : j;
    HMMA16816(RC[i][j_s][0], RC[i][j_s][1], RA[..][i][0], ..., RB[..][j_s][0], RB[..][j_s][1], ...);
}
```

