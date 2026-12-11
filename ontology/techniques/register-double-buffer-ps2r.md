# smem→레지스터 적재도 2단(RA/RB[reg_load_idx]) 이중 버퍼로 mma와 겹치기 (`register-double-buffer-ps2r`)

- 분류: `async-pipelining`
- 병목: `latency-bound`, `register-pressure`
- 사용 저장소: 1개

## 사례

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- 근거: [src/mma/mma_async_pg2s_ps2r.cu · ps2r 변형](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_pg2s_ps2r.cu), [src/mma/mma_async_stage3.cu · RA[reg_load_idx][i] / RB[reg_load_idx][j_s]](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu)
- 학습에 쓰는 법: 커널 안 내부 k 루프에서 다음 fragment 적재를 현재 mma와 겹침
- 함정: 레지스터 2배 — 워프 타일 64x64 기준 누산기 RC[4][8][2]와 합쳐 상한 확인

