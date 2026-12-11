# casadi/casadi

## 개요
기호 AD + 비선형 최적화 프레임워크. 실행 시간 핵심은 SX 식 그래프의 컴파일(명령열·작업 배열 할당), 코드 생성, 맵 병렬, 희소 야코비안.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음(수치 주장 없음) | - | verbose 시 "work array is N instead of M" 메시지만 |

## 기법
1. **수명 기반 작업 배열 재사용** — `SXFunction::init` refcount + LIFO 스택.
2. **평탄 명령열 평가** — `SXFunction::eval`.
3. **CSE** — `cse` 옵션.
4. **C 코드 생성** — `code_generator.cpp`.
5. **CALL 입력 복사 생략** — `init_copy_elision`.
6. **맵 병렬(복제별 작업 공간 분할·메모리 사전 체크아웃)** — `map.cpp` OmpMap/ThreadMap. 락 없는 배치 평가.
7. **비트벡터 희소성 전파** — `get_jac_sparsity_gen`.
8. **그래프 색칠 야코비안 압축** — `uni_coloring/star_coloring`, ad_weight.

## 검증·측정
- test/ 단위 테스트. 성능 벤치는 확인 못 함.

## 반면교사
- 병렬 맵이 빌드 옵션 없으면 경고 후 직렬.

## 출처
- https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp
- https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/map.cpp
- https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/function_internal.cpp
- https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sparsity_internal.cpp
- https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/code_generator.cpp
