# 부분 리셋을 고정 주소 bool 버퍼(torch↔warp 공유)에 마스크를 써넣고 캡처된 reset graph 재생 (`snapshot-reset`)

- 분류: `training-loop`
- 병목: `host-sync`, `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py · Simulator.reset](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py)
- 학습에 쓰는 법: 자동 리셋은 마스크 버퍼에 쓰고 고정 graph 를 재생, 리셋 env 수와 무관하게 같은 launch.
- 함정: 버퍼 주소가 바뀌면 graph 가 낡은 주소를 읽음 — data_ptr 단언으로 방지

```
if env_mask is None: self._reset_bool[:] = True
else: self._reset_bool[:] = env_mask
assert self._reset_bool.data_ptr() == self._reset_wp_array.ptr
wp.capture_launch(self._graph_captures["reset_data"])
```

