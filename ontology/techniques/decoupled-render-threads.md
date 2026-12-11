# 솔버·렌더·지표를 별도 스레드로, 공유메모리 제로카피 버퍼 (`decoupled-render-threads`)

- 분류: `async-pipelining`
- 병목: `host-sync`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- 근거: [README.md · Performance](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/README.md), [main.py · main](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/main.py)
- 효과: claim: 512×96 렌더 포함 ~297 FPS, 전체 진단 시 ~170 FPS; source: README.md; conditions: laptop CPU
- 학습에 쓰는 법: 학습 중 시각화·지표 계산을 학습 스레드와 분리하고 목표 FPS로 렌더 빈도 제한.
- 함정: 진단(지표) 계산이 FPS를 40 % 가까이 깎음

