# CALL 입력을 조립만 하는 복사 노드를 생략하고 원래 인자 포인터+오프셋을 바로 넘김(코드 생성) (`copy-elision-call-inputs`)

- 분류: `memory-layout`
- 병목: `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [casadi/casadi](../../analyses/casadi__casadi.md)

- 근거: [casadi/core/sx_function.cpp · SXFunction::init_copy_elision (copy_elision_arg, copy_elision_offset)](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp)
- 학습에 쓰는 법: 하위 함수 호출 경계의 불필요한 버퍼 복사를 없앤다.
- 함정: GlobalOptions::copy_elision_min_size==-1 이면 꺼짐

