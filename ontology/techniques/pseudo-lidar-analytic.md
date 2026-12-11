# 레이캐스트 대신 물체 위치로 각도 빈에 '가까움' 값을 해석적으로 채우는 의사 라이다(기본), 자연 라이다(mj_ray)는 선택 (`pseudo-lidar-analytic`)

- 분류: `model-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- 근거: [safety_gymnasium/bases/base_task.py · BaseTask._obs_lidar_pseudo / _obs_lidar_natural](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/bases/base_task.py)
- 학습에 쓰는 법: 관측용 센서를 정확한 레이캐스트 대신 기하 공식으로 근사해 스텝 비용을 줄임(고정 크기 관측)
- 함정: 가림(occlusion)·물체 크기 무시, 물체 수만큼 파이썬 루프

```
z = complex(*self._ego_xy(pos))  # X, Y as real, imaginary components
dist = np.abs(z)
angle = np.angle(z) % (np.pi * 2)
```

