# 샘플 스택을 'a;b;c 횟수' 한 줄로 접어 도구 간 공통 형식으로 집계 (`folded-stack-aggregation`)

- 분류: `diagnose`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [brendangregg/FlameGraph](../../analyses/brendangregg__FlameGraph.md)

- 근거: [stackcollapse-perf.pl · main loop (--inline, --kernel, --jit)](https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/stackcollapse-perf.pl), [flamegraph.pl · flow](https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/flamegraph.pl)
- 학습에 쓰는 법: py-spy·perf로 학습 프로세스 스택을 접어 '파이썬 오버헤드·데이터로더·커널 런치' 비중을 폭으로 본다
- 함정: 함수 이름을 알파벳순 정렬해 병합하므로 x축은 시간이 아님(시간순은 --flamechart)
- 함정: 프레임 포인터 없는 빌드는 스택이 끊겨 넓은 [unknown] 생김(--inline은 addr2line으로 인라인 복원)

```
#  swapper;start_kernel;rest_init;cpu_idle;default_idle;native_safe_halt 1
--minwidth NUM   # omit smaller functions. In pixels or use "%"
--flamechart     # produce a flame chart (sort by time, do not merge stacks)
```

