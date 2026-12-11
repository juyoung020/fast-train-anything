# 실행 이력 항목을 무한 큐에 넣고 소비자 스레드 하나가 플러그인·파일 기록을 처리 (`single-consumer-history-queue`)

- 분류: `postprocessing-reduction`
- 병목: `lock-contention`, `postprocessing-cost`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [DLR-RM/RAFCON](../../analyses/DLR-RM__RAFCON.md)

- 근거: [source/rafcon/core/execution/consumer_manager.py · ExecutionHistoryConsumerManager](https://github.com/DLR-RM/RAFCON/blob/9c51f9676e59478f8d105114d60a11dbe1fabaf5/source/rafcon/core/execution/consumer_manager.py)
- 학습에 쓰는 법: 학습 루프의 로깅·체크포인트 기록을 큐와 별도 스레드로 빼 스텝 지연을 막는다.
- 함정: 무한 큐라 소비가 느리면 메모리 증가

```
# Only have one thread here that will call the notify function of each consumer
# The advantage it that the consumer authors don't have to care about threading
```

