# 미분 안 쓰는 커널은 enable_backward=False 로 역방향 커널 생성·컴파일 생략 (`skip-backward-codegen`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/_src/context.py · kernel (enable_backward)](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- 학습에 쓰는 법: RL 롤아웃 커널은 순방향만 — 컴파일 시간 절반 이하(추정)

