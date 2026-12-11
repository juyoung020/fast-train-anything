# 초기 qpos/qvel 스냅샷 복원으로 리셋(재로딩 없음) (`ic-pool-masked-reset`)

- 분류: `training-loop`
- 병목: `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: done 인 환경만 인덱스로 부분 리셋 + 기준신호 재표본 / 초기 qpos/qvel 스냅샷 복원으로 리셋(재로딩 없음)

## 사례

### [Farama-Foundation/Gymnasium-Robotics](../../analyses/Farama-Foundation__Gymnasium-Robotics.md)

- 근거: [gymnasium_robotics/envs/robot_env.py · _reset_sim (mj_resetData + initial_qpos 복사 + mj_forward)](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/robot_env.py)
- 학습에 쓰는 법: 리셋 시 모델 재생성 대신 저장된 상태 복사
- 함정: 단일 스냅샷 하나 — 배치·마스크 리셋은 아님

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- 근거: [tensoraerospace/envs/b747_vec_torch.py · ImprovedB747VecEnvTorch._reset_done](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/envs/b747_vec_torch.py)
- 학습에 쓰는 법: 자동 리셋 배치 환경에서 끝난 개체만 리셋하되, 완전 GPU 상주를 원하면 where 마스크 리셋으로 바꿔 동기화를 없앤다.
- 함정: torch.where(done) 와 numel() 검사, 신호 종류별 mask.sum().item() 은 호스트 동기화를 만든다(_sample_reference_for_indices)

```
idx = torch.where(done)[0]
if idx.numel() == 0:
    return
self.state[idx] = self._x0
self._sample_reference_for_indices(idx)
```

