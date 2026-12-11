# 케이스를 단계(phase)로 나눠 단계 끝마다 재시작 가능, 정지 파일로 단계 경계에서 안전 중단, 재실행 가능 단계 검사 (`phase-restart-checkpointing`)

- 분류: `warm-start-continuation`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 세대마다 알고리즘 상태(alg_data CSV, 구버전 pkl)와 힘 데이터를 저장하고 warm_start_generation 에서 재개 / 케이스를 단계(phase)로 나눠 단계 끝마다 재시작 가능, 정지 파일로 단계 경계에서 안전 중단, 재실행 가능 단계 검사

## 사례

### [mlau154/pymead](../../analyses/mlau154__pymead.md)

- 근거: [pymead/optimization/shape_optimization.py · write_alg_data / read_alg_data / shape_optimization (warm_start_active, warm_start_generation)](https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/shape_optimization.py)
- 학습에 쓰는 법: 진화·탐색 학습의 세대 상태를 주기적으로 저장해 중단 후 같은 세대에서 재개

### [nasa/cape](../../analyses/nasa__cape.md)

- 근거: [cape/cfdx/casecntl.py · CaseRunner.run / get_phase_next (STOP_PHASE_FILE = "CAPE-STOP-PHASE")](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/casecntl.py)
- 학습에 쓰는 법: 장시간 학습을 단계로 나누고 단계 경계에서 체크포인트·정지 신호 처리(큐 시간 제한 대응)

```
STOP_PHASE_FILE = "CAPE-STOP-PHASE"
j = self.get_phase_next()
```

