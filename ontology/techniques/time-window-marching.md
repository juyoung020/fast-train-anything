# 시간 영역을 창으로 나눠 순차 학습, 앞 창 끝 예측을 다음 창 초기조건으로 (`time-window-marching`)

- 분류: `warm-start-continuation`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [pinneapple_neural/trainer/time_marching.py · TimeMarchingTrainer.march](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/time_marching.py)
- 학습에 쓰는 법: 긴 지평 문제를 짧은 창 커리큘럼으로 나눔.
- 함정: 창마다 새 네트워크(model_factory) → 창 경계 오차 누적

