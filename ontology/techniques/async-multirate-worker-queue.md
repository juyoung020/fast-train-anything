# 무거운 저주파 서브모델(엔진 덱 10 Hz)과 I/O(시각화 60 Hz·디스크 로깅)를 별도 프로세스·스레드와 maxsize=1 최신값 큐로 비동기 분리 (`async-multirate-worker-queue`)

- 분류: `cpu-parallel`
- 병목: `python-overhead`, `serialization`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [flight-test-engineering/PSim-RCAM](../../analyses/flight-test-engineering__PSim-RCAM.md)

- 근거: [psim/propulsion.py · engine_worker](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/propulsion.py), [main.py · __main__](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/main.py), [psim/helpers.py · disk_logging_worker](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/helpers.py)
- 학습에 쓰는 법: 시뮬레이션 로깅·체크포인트·시각화 같은 비결정 부가 I/O를 백그라운드 워커로 빼내어 물리·학습 핫루프의 꼬리 지연을 없앤다.
- 함정: 비동기 최신값 큐는 실행 타이밍에 따라 지연 스텝 수가 달라져 결정론적 재현이 깨짐(학습/검증 시에는 동기식·결정론 경로 필요)
- 함정: mp.Queue는 피클링 비용이 들고 Windows spawn 방식에서는 전역 초기화가 워커마다 중복 실행됨

```
jobs_queue = mp.Queue(maxsize=1)
results_queue = mp.Queue(maxsize=1)
if not results_queue.empty():
    results_queue.get_nowait()
results_queue.put(results)
```

