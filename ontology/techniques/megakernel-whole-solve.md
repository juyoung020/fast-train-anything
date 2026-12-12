# 연산별 커널 대신 풀이 전체 하나 (`megakernel-whole-solve`)

- 분류: `kernel-structure`
- 병목: `memory-roundtrip`, `python-overhead`
- 사용 저장소: 1개

다른 이름: 매 추적마다 살아있는 객체에서 정수(단계 종류)·실수(값) 계획 표를 만들고 numba 커널 하나가 모든 면을 통과

## 사례

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [optiland/surfaces/_trace_plan.py · trace_with_plan / 계획 빌더](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/_trace_plan.py), [optiland/backend/numpy_backend/_trace_kernel.py · _trace_blocks / trace_plan / trace_basic_plan](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/backend/numpy_backend/_trace_kernel.py)
- 학습에 쓰는 법: 구성 요소 목록(면·장애물·센서)을 매 호출 작은 표로 직렬화해 단일 커널에 넘기는 '데이터 주도 메가커널'
- 함정: 첫 추적은 컴파일에 수 초 — numba 디스크 캐시로 이후 프로세스는 1초 미만
- 함정: 계획을 캐시하지 않아 객체 변경이 다음 추적에 바로 반영(빌드 비용은 작음)

```
# two small tables with one row per surface, an integer table (the kind of
# each step) and a float table (the values of each step). No plan is kept between traces
```

