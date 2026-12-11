# GPU 텐서 핸들의 상주 여부를 추적해 불필요한 gather(장치→호스트 복사) 회피 (`gpu-residency-tracking`)

- 분류: `memory-layout`
- 병목: `host-sync`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [runmat-org/runmat](../../analyses/runmat-org__runmat.md)

- 근거: [crates/runmat-accelerate/src/fusion_residency.rs · mark, is_resident, clear_inputs](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/fusion_residency.rs)
- 학습에 쓰는 법: 롤아웃 버퍼·관측이 GPU에 있는지 추적해 호스트 왕복을 명시적으로만 허용
- 함정: 전역 Mutex<HashSet> 잠금이 핫패스에 있음

