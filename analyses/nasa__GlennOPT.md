# nasa/GlennOPT 분석

## 개요
NASA Glenn의 파이썬 진화 최적화 도구. 평가 함수는 외부 명령(`python evaluation.py`)으로, 개체마다 폴더를 만들어 하위 프로세스로 실행한다. DE(sode), NSGA-III, NSGA-III+대리 신경망(nsga3_ml), nsopt. relevance: partial(비싼 평가 기반 블랙박스 최적화).

## 속도 주장
| 주장 | 출처 |
|---|---|
| 없음 | - |

## 기법
### 대리모델 내부 세대 (surrogate-inner-generations)
- `nsga3_ml.py` `optimize_from_population`: 모든 개체로 MLP(기본 64×4, AdamW, MSE, epochs=100) 학습 → `ml_evals`(기본 5) 세대를 대리모델로만 진화 → 실제 평가 1회 → 대리모델 vs 실제 MSE 기록.
- 학습에 쓰는 법: 비싼 평가(시뮬·RL 실행) 기반 탐색에 대리모델 내부 루프.

### 실패 평가 벌칙 (failed-eval-penalty-value)
- 목적값 = `value_if_failed`면 실패. 진화 연산이 자연히 도태.

### 프로세스 풀 + 타임아웃 (subprocess-eval-pool-timeout)
- `evaluate_population`: 동시 실행 수 꽉 차면 폴링, `execution_timeout`(분) 초과 시 SIGTERM, 로그·폴더 보존. `machinefile.txt`를 `cores_per_execution`씩 잘라 실행별 머신파일 작성.
- 함정: 프로세스마다 `time.sleep(0.1)` → 대기가 동시 수에 비례. PIPE 미소비.

### 재시작 (restart-from-population-folder)
- `restart_file.csv`, `history.csv`, 세대 폴더에서 재개.

## 검증
- 해석 함수 예제·노트북만.

## 반면교사
- 폴링 sleep 위치, 매 세대 대리모델 처음부터 재학습.

## 출처
- https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/optimizers/nsga3_ml.py
- https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/base/optimizer.py
- https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/helpers/parallel_settings.py
