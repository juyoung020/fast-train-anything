# 문서(스킬 참고자료) 코드 블록을 AST로 추출해 CPU 가짜 객체로 회귀 테스트 (`doc-snippet-regression-test`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [K-Dense-AI/scientific-agent-skills](../../analyses/K-Dense-AI__scientific-agent-skills.md)

- 근거: [tests/optimize-for-gpu/test_documented_algorithms.py · documented_function](https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/tests/optimize-for-gpu/test_documented_algorithms.py)
- 학습에 쓰는 법: 스킬·문서 속 예제 코드가 썩지 않게 CI에서 실행
- 함정: CUDA 실행 자체는 검증하지 않음(주석 명시)

```
for block in re.findall(r"```python\n(.*?)```", source, re.S):
    tree = ast.parse(textwrap.dedent(block))
```

