# 모든 env 의 카메라를 GPU 배치 렌더(SAPIEN 래스터)로 한 번에, 포즈는 GPU 인덱스로 연결 (`gpu-batched-rendering`)

- 분류: `postprocessing-reduction`
- 병목: `gpu-idle`, `pcie-transfer`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- 근거: [mani_skill/envs/scene.py · _sapien_update_render (_setup_gpu_rendering, set_gpu_pose_batch_index)](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py)
- 효과: claim: RGBD+분할 30,000+ FPS; source: README.md; conditions: RTX 4090, 조건 미기재
- 학습에 쓰는 법: 픽셀 관측 RL 에서 렌더→관측 텐서를 GPU 에서 끝냄
- 함정: 레이트레이싱 병렬 모드 없음(래스터만) — Isaac Lab 과 비교 시 품질 차이 문서화

