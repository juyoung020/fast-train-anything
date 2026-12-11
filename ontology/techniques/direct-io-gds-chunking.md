# GDS(GPUDirect Storage) 읽기 조각 2MB, O_DIRECT 정렬 4KB 를 2의 거듭제곱으로 조정 (`direct-io-gds-chunking`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- 근거: [docs/advanced_topics_performance_tuning.rst · Readers fine-tuning (DALI_GDS_CHUNK_SIZE, DALI_ODIRECT_ALIGNMENT)](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst)
- 학습에 쓰는 법: 큰 numpy 데이터셋은 페이지 캐시를 거치지 않는 O_DIRECT/GDS 로 읽는다
- 함정: 최적값은 파일 시스템·GDS 버전에 따라 다름

