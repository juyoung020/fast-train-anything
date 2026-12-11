# 설정·경로를 정규화한 SHA-256 지문으로 벤치 지표 디스크 캐시·무효화 (`fingerprint-metrics-cache`)

- 분류: `data-pipeline`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/physicsnemo-cfd](../../analyses/NVIDIA__physicsnemo-cfd.md)

- 근거: [physicsnemo/cfd/evaluation/benchmarks/metrics_cache.py · metrics_cache_fingerprint, _canonical_fingerprint_path, _stable_json](https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/evaluation/benchmarks/metrics_cache.py)
- 학습에 쓰는 법: 평가 지표를 설정 지문으로 캐시해 같은 체크포인트 재평가를 건너뛴다.
- 함정: 로컬 Hub 캐시 경로는 지문에서 비워 기계 간 캐시 키가 같게

