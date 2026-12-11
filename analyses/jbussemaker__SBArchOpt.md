# jbussemaker/SBArchOpt

- 커밋 `b7870504`, Python, MIT, 별 22. DLR 시스템 아키텍처(계층·혼합 이산) 대리모델 최적화.
- relevance: partial — 비싼 평가(시뮬·학습)의 HPO/설계 탐색 재료. 수치 가속은 없음.

## 속도 주장
없음.

## 기법
### 1. 숨은 제약 예측 (`hidden-constraint-pov`)
- `hc_strategy.py::PredictionHCStrategy` — 랜덤포레스트/GP 분류기로 유효 확률(PoV)을 예측, `min_pov - pov` 부등식 제약(기본 min_pov 0.25) 또는 `1-(1-f)*pov`로 목적 가중.
- 대안: 거부(Rejection), 최악값 대입(GlobalWorstReplacement).
- 학습 활용: 발산하는 학습 설정을 미리 피함.

### 2. 계층 설계벡터 보정·대체 (`hierarchical-x-correction-imputation`)
- `design_space.py::correct_x/impute_x`, `correction.py::ClosestEagerCorrector`. 비활성 변수를 고정값으로 → 같은 아키텍처 중복 평가 제거. `imputation_ratio`로 계층 정도 측정.

### 3. KPLS 크리깅 (`kpls-reduced-kriging`)
- `models.py::get_md_kriging_model` — kpls_n_comp가 차원보다 크면 끔, KPLS면 계층 무시·범주 연속 완화.

### 4. 앙상블 획득 배치 (`ensemble-acq-pareto-batch`)
- `infill.py` — 단일목적은 [EI, LCB, PoI], 다목적은 MinimumPoI 두 종을 목적으로 두고 NSGA 생존으로 n_parallel개 선택.

### 5. 저장·재시작, 극단 장벽 (`checkpoint-restart-optimizer`, `failed-eval-penalty-value`)
- `storage_restart.py::ArchOptEvaluator` — 배치(n_batch)마다 pickle, 실패값 장벽.

## 검증
- `sb_arch_opt/tests` 단위 테스트. 성능 측정 없음.

## 반면교사
- 실패점 단순 거부는 실패 영역 반복 제안 위험.

## 출처
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/hc_strategy.py
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/models.py
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/infill.py
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/design_space.py
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/correction.py
- https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/pymoo_interface/storage_restart.py
