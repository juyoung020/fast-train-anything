# island 분할 솔버 + 잠든 트리 조기 return (`island-sleep-skip`)

- 분류: `divergence`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/island.py · (island 분할)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/island.py), [mujoco_warp/_src/sleep.py · _tree_asleep](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/sleep.py)
- 학습에 쓰는 법: 정지한 물체가 많은 장면(조작 과제)에서 잠든 부분 계산을 건너뛴다.
- 함정: megakernel 은 잠든 DOF 를 마스크하지 않아 sleep 과 함께 못 씀

