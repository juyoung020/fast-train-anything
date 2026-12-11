# arriemeijer-creator/AeroJAX

- 분야: 실시간 대화형 2D 비압축 CFD / JAX, 미분 가능
- 별 365

## 속도 주장
- "~297 FPS at 512×96 on a laptop CPU" (렌더 포함, GPU 불필요)
- 셀 갱신 환산(조사 에이전트 계산): 약 1.5e7 셀/s, 2048×384에서 약 2.9e7 셀/s

## 속도를 낸 방법
- **jit static_argnames** (`solver/pure_functions/step.py:49`): 스킴·솔버 선택을 static 인자로 → 바뀔 때만 재컴파일
- **다중격자 V-cycle·smoother를 `lax.scan` 고정 횟수로** (`pressure_solvers/multigrid_solver.py`) → 데이터 의존 분기·호스트 동기화 제거
- 솔버·렌더·지표를 별도 스레드, 공유메모리 복사 없이
- 실행 중 압력 솔버(FFT, CG, Multigrid, Neural Operator)·LES 모델 교체, 장애물은 Brinkman 벌칙법으로 다음 스텝에 주입

## 검증
- Ghia LDC 와류 중심 비교 (`validation/ldc_validator.py`) 정도
- README가 직접 "CL/CD는 경향만 맞고 정량적으로 믿을 수 없다"(Brinkman 벌칙법)
