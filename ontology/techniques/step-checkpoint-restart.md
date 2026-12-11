# 단계별 HDF5 체크포인트와 재시작 (`step-checkpoint-restart`)

- 분류: `data-pipeline`
- 병목: `developer-time`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: N 분마다 resume.pt(가중치·옵티마이저·단계 위치·RNG) 저장, 중단 후 같은 지점부터 / 단계별 HDF5 체크포인트와 재시작

## 사례

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- 근거: [scripts/train_a.py · Resume / --checkpoint-min](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/scripts/train_a.py)
- 학습에 쓰는 법: 선점형 클러스터 학습은 시간 기준 체크포인트와 RNG 상태 저장으로 결과 동일성을 유지하며 재개한다.
- 함정: 기계 관련 인자(threads, device, compile, checkpoint_min)는 재개 키에서 제외해 다른 장치로 이어 학습 가능

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/utils/storage.py · HDF5Storage.save_step](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/utils/storage.py), [smcpy/smc/samplers.py · SamplerBase._initialize (is_restart)](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/samplers.py)
- 학습에 쓰는 법: 긴 보정·학습을 단계 경계에서 저장, 재시작 시 마지막 단계와 스케줄부터 이어감
- 함정: 매 단계 파일을 열고 닫음 — 단계가 짧으면 입출력 비중 커짐(추정)

