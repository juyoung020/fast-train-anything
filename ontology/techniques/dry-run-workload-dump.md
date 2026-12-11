# dry_run 으로 작업량(점유 셀·광선 수)만 덤프해 알고리즘 A/B (`dry-run-workload-dump`)

- 분류: `diagnose`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [benchmarks/occupancy_ab.py · sim_radar(..., dry_run=True, log_path=...)](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/occupancy_ab.py)
- 학습에 쓰는 법: C++ 수정 없이 작업량 카운트만으로 대안 알고리즘 비용을 사전 비교
- 함정: B 안 수치를 믿기 전에 파이썬 재현 공식을 A 안 실제 총합과 먼저 대조(파일 docstring)

