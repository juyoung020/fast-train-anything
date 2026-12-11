# PhysX GPU 메모리 설정(접촉·쌍 버퍼 용량)을 과제별 sim_config 로 미리 지정 (`gpu-memory-presizing`)

- 분류: `memory-layout`
- 병목: `correctness-risk`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- 근거: [mani_skill/envs/sapien_env.py · physx.set_gpu_memory_config(**gpu_mem_config)](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py)
- 학습에 쓰는 법: env 수를 늘릴 때 접촉 버퍼를 과제에 맞춰 늘림
- 함정: 너무 작으면 접촉이 버려짐(PhysX 경고), 너무 크면 메모리 낭비

