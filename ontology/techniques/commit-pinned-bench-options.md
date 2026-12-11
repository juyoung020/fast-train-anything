# 커밋 타임스탬프별로 옵션을 바꿔 과거 릴리스와 같은 장면을 재현하는 벤치 (`commit-pinned-bench-options`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [tests/benchmarks/test_rigid.py · get_file_morph_options](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/tests/benchmarks/test_rigid.py)
- 학습에 쓰는 법: 기본값이 바뀌어도 성능 추이 그래프가 같은 작업을 비교하도록

