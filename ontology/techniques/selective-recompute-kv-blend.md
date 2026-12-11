# 접두사가 아닌 위치에서 가져온 KV 를 이어 붙이고 교차 어텐션 오차가 큰 일부 토큰만 재계산(CacheBlend) (`selective-recompute-kv-blend`)

- 분류: `kv-cache`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [LMCache/LMCache](../../analyses/LMCache__LMCache.md)

- 근거: [csrc/cuda/blend_kernels.cu · execute_cb_retrieve_plan](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/blend_kernels.cu), [README.md · Non-prefix KV reuse](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/README.md)
- 학습에 쓰는 법: RAG 형 평가처럼 문서 조각 순서가 바뀌는 입력에서 조각별 KV 를 재사용
- 함정: 결과 변경형 — 품질(정답률) 게이트 필요

