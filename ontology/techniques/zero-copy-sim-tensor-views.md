# PhysX GPU 버퍼(cuda_rigid_body_data 등)를 torch 텐서 뷰로 노출해 복사 없이 읽기·쓰기 (`zero-copy-sim-tensor-views`)

- 분류: `gpu-residency`
- 병목: `host-sync`, `memory-roundtrip`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- 근거: [mani_skill/envs/scene.py · ManiSkillScene._setup (self.px.cuda_rigid_body_data.torch())](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py), [mani_skill/envs/scene.py · get_pairwise_contact_impulses (query.cuda_impulses.torch())](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py)
- 학습에 쓰는 법: 관측·보상을 시뮬 메모리에서 바로 torch 연산으로, CPU 경유 없음
- 함정: 뷰는 다음 fetch 에서 덮어써지므로 보관하려면 clone

```
self.px.cuda_rigid_body_data.torch()[:, 7:] = torch.zeros_like(...)
pairwise_contact_impulses = query.cuda_impulses.torch().clone()
```

