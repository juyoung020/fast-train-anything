# 두 번째 NVMe 사본에서 병렬 읽기 (`multi-disk-mirror-read`)

- 분류: `data-pipeline`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [README.md · COLI_MODEL_MIRROR](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/README.md)
- 효과: claim: +37.5% decode; source: README.md; conditions: 독립 컨트롤러의 NVMe 2개
- 학습에 쓰는 법: 대용량 데이터셋 스트리밍 학습은 사본을 다른 컨트롤러 디스크에 두고 읽기를 나눈다.

