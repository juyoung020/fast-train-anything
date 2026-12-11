# 컴파일은 <root>/tmp/<uuid> 에서, fsync 후 디렉터리 rename 으로 원자적 게시 + .committed 표식 — 여러 노드·사용자가 같은 캐시 디렉터리를 안전하게 공유 (`atomic-publish-cache`)

- 분류: `jit-compilation`
- 병목: `correctness-risk`, `developer-time`, `preprocessing-cost`, `recompilation`
- 사용 저장소: 2개

다른 이름: 모델 다운로드 캐시를 스테이징 후 os.replace 한 번으로 게시(.complete 표식), 파일 잠금 / 컴파일은 <root>/tmp/<uuid> 에서, fsync 후 디렉터리 rename 으로 원자적 게시 + .committed 표식 — 여러 노드·사용자가 같은 캐시 디렉터리를 안전하게 공유

## 사례

### [deepseek-ai/DeepJIT](../../analyses/deepseek-ai__DeepJIT.md)

- 근거: [include/deep_jit/cache/disk.hpp · commit (fsync_dir, std::filesystem::rename)](https://github.com/deepseek-ai/DeepJIT/blob/c1d103f455beace5b3d79f94581acbd88877f1e7/include/deep_jit/cache/disk.hpp)
- 학습에 쓰는 법: 다중 노드 학습 시작 시 모든 랭크가 같은 커널을 각자 컴파일하는 낭비를 공유 캐시로 제거.
- 함정: rename 이 file_exists 면 남이 먼저 게시한 것 — .committed 확인 후 그대로 사용.

### [google-deepmind/mujoco_menagerie](../../analyses/google-deepmind__mujoco_menagerie.md)

- 근거: [python/src/mujoco_menagerie/_cache.py · module header](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/python/src/mujoco_menagerie/_cache.py)
- 학습에 쓰는 법: 여러 학습 워커가 같은 자산을 내려받을 때 원자적 게시+잠금으로 중복 다운로드·반쯤 쓴 파일을 막는다.
- 함정: 같은 파일시스템이어야 원자적 replace

```
# A model is published or absent: models/<name>-<oid16>/.complete is the only
# existence test, and publishing is one os.replace from a staging dir on the
# same filesystem.
```

