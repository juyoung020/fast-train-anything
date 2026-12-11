# 매 배치 평가 결과 pickle 저장 → 이전 결과로 재시작 (`checkpoint-restart-optimizer`)

- 분류: `data-pipeline`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- 근거: [sb_arch_opt/algo/pymoo_interface/storage_restart.py · ArchOptEvaluator(n_batch) / _store_intermediate / initialize_from_previous_results](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/pymoo_interface/storage_restart.py)
- 학습에 쓰는 법: 긴 HPO 캠페인은 배치마다 누적 개체군을 저장해 중단 후 평가 낭비 없이 이어간다.
- 함정: pickle 은 코드 버전이 바뀌면 깨질 수 있음

