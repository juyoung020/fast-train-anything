# 정적 장애물 기하를 한 번 텐서화해 장치에 상주, 매 스텝 충돌 검사를 장치에서 (`device-resident-static-geometry`)

- 분류: `memory-layout`
- 병목: `host-sync`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- 근거: [rotorpy/simulate.py · world_collision_tensors / simulate_batch](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/simulate.py)
- 학습에 쓰는 법: 장애물·맵 같은 불변 데이터는 리셋/초기화 때 GPU 텐서로 만들어 두고 스텝 루프에선 읽기만
- 함정: 같은 루프의 done 판정은 여전히 numpy 로 내려와 동기화가 남음

```
# Precompute the collision geometry on the vehicle's device so the per-step
# check never round-trips the state to numpy.
collision_tensors = world_collision_tensors(world, initial_states['x'].device, initial_states['x'].dtype)
```

