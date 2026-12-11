# 외부 시뮬과의 왕복을 K 스텝 묶음으로 줄여 IPC 비용 분할 상환 (`chunked-cosim-steps`)

- 분류: `training-loop`
- 병목: `host-sync`, `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LeonardoAVONI/WingLoop](../../analyses/LeonardoAVONI__WingLoop.md)

- 근거: [README.md · either step by step or in chunks of K timesteps](https://github.com/LeonardoAVONI/WingLoop/blob/a518baff554958327f05a3b633f538789bea13fc/README.md), [WingLoop_Library/WingLoop.py · (시간 진행 루프)](https://github.com/LeonardoAVONI/WingLoop/blob/a518baff554958327f05a3b633f538789bea13fc/WingLoop_Library/WingLoop.py)
- 학습에 쓰는 법: 외부 바이너리 시뮬 RL에서 action repeat·K스텝 묶음으로 프로세스 왕복 횟수를 줄인다
- 함정: K를 키우면 제어 주기가 길어져 제어 품질과 맞교환(액션 반복과 같음)

