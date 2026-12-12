# 식 템플릿(CwiseBinaryOp 등) + evaluator 로 a+b*c 같은 원소별 식을 한 루프·한 패킷 연산으로 융합 (`expression-template-lazy-eval`)

- 분류: `kernel-fusion`
- 병목: `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개

다른 이름: 식 템플릿(CwiseBinaryOp 등) + evaluator 로 a+b*c 같은 원소별 식을 한 루프·한 패킷 연산으로 융합, 곱셈만 noalias 없으면 임시 생성

## 사례

### [libeigen/eigen](../../analyses/libeigen__eigen.md)

- 근거: [Eigen/src/Core/CoreEvaluators.h · evaluator<CwiseBinaryOp>](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/CoreEvaluators.h), [Eigen/src/Core/AssignEvaluator.h · dense_assignment_loop (LinearVectorizedTraversal)](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/AssignEvaluator.h)
- 학습에 쓰는 법: CPU 쪽 보상·관측 계산에서 중간 배열 없이 한 번 순회
- 함정: auto 로 식을 받으면 지연 평가가 댕글링 참조가 됨
- 함정: 행렬 곱은 별칭 가정으로 임시를 만듦 → C.noalias() += A*B

