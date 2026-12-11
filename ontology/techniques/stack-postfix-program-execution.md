# 전위 토큰을 역순 스택으로 실행해 데이터 전체에 벡터화 평가 (`stack-postfix-program-execution`)

- 분류: `vectorization`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [WassimTenachi/PhySO](../../analyses/WassimTenachi__PhySO.md)

- 근거: [physo/physym/execute.py · ExecuteProgram](https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/execute.py)
- 학습에 쓰는 법: 기호 후보 평가는 데이터 축을 torch 벡터화하고 토큰 루프만 파이썬으로 둔다.
- 함정: 프로그램 단위 파이썬 루프(토큰 수만큼) - 데이터 축만 벡터화, 프로그램 축은 순차

```
for i in range (start, -1, -1):
    ...
    args = curr_stack[-token.arity:][::-1]
    res = token.function(*args)
    curr_stack = curr_stack[:-token.arity]
    curr_stack.append(res)
```

