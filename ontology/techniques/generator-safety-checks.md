# 생성 코드 해시·잔차 검사 (`generator-safety-checks`)

- 분류: `codegen`
- 병목: `correctness-risk`
- 사용 저장소: 1개

다른 이름: 정적 sparse LU 펼침 + 잔차 검사, 생성 코드 해시 변경 시 최엄격 검사 복귀

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/cuda/_sparse_lu.py · static pivot-free sparse LU](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/_sparse_lu.py), [gradsolve/cuda/_lanes.py · residual checks](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/_lanes.py)
- 학습에 쓰는 법: 생성 커널은 해시로 추적하고 바뀌면 자동으로 엄격 검증을 돈다.

