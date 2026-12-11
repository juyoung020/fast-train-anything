# plasma-umass/scalene

## 개요
줄 단위 CPU(파이썬/네이티브/시스템)·GPU·메모리·복사량 프로파일러. LD_PRELOAD `libscalene`이 malloc/free/memcpy를 감싸고, 파이썬 쪽은 타이머 시그널로 샘플.

## 속도 주장
| 주장 | 출처 |
|---|---|
| 오버헤드 보통 10–20% 이하 | README.md |
| Pyperformance에서 35% 슬로다운 | README.md |

## 기법
### 파이썬/네이티브 분리 (`signal-deferral-python-native-split`)
CPython은 시그널을 바이트코드 경계에서만 처리 → C 호출 중 시그널은 지연. 지연된 초과 시간 = 네이티브 시간. `c_time = max(elapsed.virtual - python_time, 0)`, 벽시계 모드는 CALL 직후면 네이티브로.
### 임계 할당 샘플링 (`threshold-allocation-sampling`)
`ThresholdSampler`: 할당·해제 누계 차이가 1MB를 넘을 때만 기록. 비용은 덧셈 하나+분기(unlikely). 0 창 금지(형식 모델 전제).
### 복사량 샘플링 (`copy-volume-sampling`)
memcpy 래퍼, 7MB 간격.
### 형식 검증 (`formally-verified-profiler-core`)
formal/lean — 샘플러·귀속 성질 증명, 추출 코어.

## 학습에 쓰는 법
`scalene run --cpu-only train.py` → 순수 파이썬 비중 높은 줄을 벡터화. 메모리 증가 줄 = 버퍼 누수 후보. 복사량 큰 줄 = 장치 간 전송.

## 출처
- https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/scalene/scalene_cpu_profiler.py
- https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/include/thresholdsampler.hpp
- https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/include/sampleheap.hpp
- https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/README.md
