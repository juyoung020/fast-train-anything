# 장치 메모리 예산에 맞춘 광선 타일 크기 (`memory-budgeted-tiling`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [CHANGELOG.md · sim_rcs per-tile ray count capped by a constant that did not account for the size of a ray](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- 효과: claim: 2.69 s → 0.23 s; source: CHANGELOG.md; conditions: RTX 3050 4 GB, 5x5 m 판 77 GHz
- 학습에 쓰는 법: 배치/환경 수를 바이트 예산(원소 크기 × 개수)으로 계산
- 함정: 상한을 개수로만 정하면 4 GB 카드에서 4.97 GB 요청 → 실패 대신 PCIe 페이징으로 조용히 느려짐

