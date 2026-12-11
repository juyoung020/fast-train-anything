# Warp 커널 AST 분석기(LSP/VSCode, pre-commit)로 atomic 등 위험 패턴 표시 (`kernel-static-analyzer`)

- 분류: `verification`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [contrib/kernel_analyzer/kernel_analyzer/ast_analyzer.py · (AST 분석)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/contrib/kernel_analyzer/kernel_analyzer/ast_analyzer.py)
- 학습에 쓰는 법: GPU 환경 코드에 비결정 atomic 사용을 정적 검사로 드러내고 의도적 사용만 주석으로 허용.

```
wp.atomic_add(nsolving_out, 0, 1)  # kernel_analyzer: ignore[atomic]
```

