# 측정한 사용 빈도로 가중치를 VRAM/RAM/디스크 계층에 배치(LRU+고정 핫셋) (`heat-based-tiered-residency`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [c/cu_tier.h · cut_plan, cut_put, cut_resident, cut_score](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/cu_tier.h), [README.md · How it works: A JIT for weights (.coli_usage)](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/README.md)
- 학습에 쓰는 법: VRAM 보다 큰 리플레이 버퍼·상대 풀·모델 풀은 사용 빈도로 GPU/RAM/디스크에 나눠 두고 핫셋을 고정한다.
- 함정: 적중률만 보면 안 됨: 적중률이 낮아도 GPU 밀집 계산이 더 많은 읽기를 상쇄하면 더 빠를 수 있음(docs/benchmarking.md)
- 함정: 추정 계산 균형으로 배치하면 쓸모 있는 상주 가중치를 쫓아내 -46.2%(failure ledger)

