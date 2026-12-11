# nogil 컴파일 커널을 스레드 풀이 공유 카운터로 다음 조각을 가져가며 실행(스레드당 약 4 조각, 최소 8 블록), 결과 비트 동일 (`nogil-dynamic-part-scheduling`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `straggler`
- 사용 저장소: 1개

## 사례

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [optiland/surfaces/_trace_plan.py · _run_kernel / _run_parts (_PARTS_PER_THREAD=4, _MIN_PART_BLOCKS=8, _MIN_THREADED_RAYS=8192)](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/_trace_plan.py)
- 학습에 쓰는 법: CPU 다중 환경 스텝을 정적 분할 대신 작은 조각 + 동적 큐로 나눠 느린 코어 영향 감소
- 함정: NumPy 연산은 GIL 을 잡고 시작하므로 흡수 강도 계산 단계는 최대 4 스레드로 제한
- 함정: 풀 스레드에는 호출 스레드의 context var(epoch 등)가 없음

```
# the calling thread and the n - 1 threads of a private pool take the next part from a
# shared counter until no part is left, so a thread that the system slows down does not hold back the others.
```

