# 식 트리를 위상정렬된 평탄 명령 배열(op,i0,i1,i2)로 바꿔 switch 루프 하나로 수치 평가 (`flat-instruction-tape-eval`)

- 분류: `kernel-structure`
- 병목: `cache-miss`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [casadi/casadi](../../analyses/casadi__casadi.md)

- 근거: [casadi/core/sx_function.cpp · SXFunction::eval (for (auto&& e : algorithm_) switch(e.op))](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp)
- 학습에 쓰는 법: 동적 그래프 순회 대신 한 번 펴 둔 명령열을 반복 실행해 객체·포인터 추적 비용을 없앤다.
- 함정: 인터프리터 switch 분기 비용 — 고속 경로는 코드 생성

