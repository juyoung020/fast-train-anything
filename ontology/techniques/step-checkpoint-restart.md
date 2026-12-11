# 시뮬 상태(블록·이벤트)를 JSON+npz 체크포인트로 저장·복원 (`step-checkpoint-restart`)

- 분류: `data-pipeline`
- 병목: `developer-time`, `wallclock-eval-cost`
- 사용 저장소: 4개

다른 이름: N 분마다 resume.pt(가중치·옵티마이저·단계 위치·RNG) 저장, 중단 후 같은 지점부터 / 단계별 HDF5 체크포인트와 재시작 / 세대 결과를 .mat 로 저장하고 다음 실행 때 마지막 개체군으로 이어 시작 / 시뮬 상태(블록·이벤트)를 JSON+npz 체크포인트로 저장·복원

## 사례

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- 근거: [AirOptimizer.m · MO=load('GAOutput_MO.mat'); gen_intial=unique(MO.population,'rows')](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/AirOptimizer.m), [gaoutfun.m · writematrix(state.Population, ... 'CurrentPopulation_%04d')](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/gaoutfun.m)
- 학습에 쓰는 법: 긴 탐색을 세대 단위로 저장해 잡 제한 시간 넘어 이어가기
- 함정: MaxTime 172000 초(약 48시간) 상한 — 잡 제한 시간에 맞춰 끊고 재시작하는 운용(추정)

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- 근거: [scripts/train_a.py · Resume / --checkpoint-min](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/scripts/train_a.py)
- 학습에 쓰는 법: 선점형 클러스터 학습은 시간 기준 체크포인트와 RNG 상태 저장으로 결과 동일성을 유지하며 재개한다.
- 함정: 기계 관련 인자(threads, device, compile, checkpoint_min)는 재개 키에서 제외해 다른 장치로 이어 학습 가능

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/utils/storage.py · HDF5Storage.save_step](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/utils/storage.py), [smcpy/smc/samplers.py · SamplerBase._initialize (is_restart)](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/samplers.py)
- 학습에 쓰는 법: 긴 보정·학습을 단계 경계에서 저장, 재시작 시 마지막 단계와 스케줄부터 이어감
- 함정: 매 단계 파일을 열고 닫음 — 단계가 짧으면 입출력 비중 커짐(추정)

### [pathsim/pathsim](../../analyses/pathsim__pathsim.md)

- 근거: [src/pathsim/simulation.py · Simulation.save_checkpoint / load_checkpoint](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/simulation.py)
- 학습에 쓰는 법: 긴 워밍업 이후 상태를 저장해 에피소드 리셋 때 재시뮬 없이 복원한다.
- 함정: 외부 이벤트는 타입+삽입 순서로 키를 매김 - 순서가 바뀌면 복원 불일치

