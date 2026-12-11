# 생성 코드를 정규식으로 패치해 솔버 실행 시간·상태 통계 구조체와 QP 실패 조기 반환 삽입 (`inject-solver-runtime-stats`)

- 분류: `diagnose`
- 병목: `correctness-risk`, `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/impact](../../analyses/meco-group__impact.md)

- 근거: [impact/mpc.py · MPC.patch_codegen](https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py)
- 학습에 쓰는 법: 생성 솔버를 블랙박스로 쓰지 말고 풀이 시간과 실패 코드를 함께 돌려받아 학습 데이터에서 실패 샘플을 걸러낸다.
- 함정: clock() 는 프로세스 CPU 시간이라 다중 스레드·대기 시간이 벽시계와 다르다
- 함정: 생성 코드 문자열 패턴에 의존해 CasADi 버전이 바뀌면 깨질 수 있다(fmax 버그 우회 등 버전별 패치 포함)

```
if ("return 0;" in line ...) and fun_context=="solver":
    s = "\tend_t = clock();\n"
    s+= "\tCASADI_PREFIX(stats).runtime = (casadi_real)(end_t - start_t) / CLOCKS_PER_SEC;\n"
...
if qp_error_on_fail: ... line = "if (flag) return -100;\n" + line
```

