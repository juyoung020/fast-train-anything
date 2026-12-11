# 모든 물체·관절 상태를 스텝당 한 번 gpu_apply_* 묶음, 한 번 gpu_fetch_* 묶음으로 동기화하고 순서 위반은 assert (`batched-apply-fetch-once`)

- 분류: `launch-sync`
- 병목: `correctness-risk`, `host-sync`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- 근거: [mani_skill/envs/scene.py · ManiSkillScene._gpu_apply_all](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py), [mani_skill/envs/scene.py · ManiSkillScene._gpu_fetch_all](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py)
- 학습에 쓰는 법: 개체별 setter 대신 스텝 경계에서 일괄 동기화
- 함정: apply 후 fetch 없이 다시 apply 하면 "디버그 불가능한 정의되지 않은 동작"(주석)
- 함정: 정적 물체가 없을 때만 해당 fetch 생략

```
assert not self._needs_fetch, "Once _gpu_apply_all is called, you must call _gpu_fetch_all before ..."
# fetch: "Should only be called at most once per simulation step"
```

