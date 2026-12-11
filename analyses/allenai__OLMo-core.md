# allenai/OLMo-core — 학습 외 비용(로깅·체크포인트·동기화) 제거

## 개요
OLMo 2/3 학습기. 커널보다 학습 루프의 후처리·동기화 비용을 줄이는 설계가 핵심.

## 기법
1. **비동기 bookkeeping** (`train/trainer.py`): 지표를 장치 텐서로 쌓다가 `metrics_collect_interval`(5)마다 CPU로 옮겨 gloo 프로세스 그룹 + 스레드풀에서 reduce. docstring: "logging metrics always requires a host-device sync".
2. **비동기 체크포인트** (`train/callbacks/checkpointer.py`): 별도 그룹, Future, 다음 저장 직전에만 대기. 마지막은 동기.
3. **동기화 없는 스텝 건너뛰기** (`optim/skip_step_optimizer.py`): 128스텝 롤링 평균+6σ 판정을 0/1 텐서로 갱신식에 곱함 — `if` 없음.
4. **수동 GC 콜백**, **사전 토큰 numpy + 패킹 소스**, **GCP 토폴로지 랭크 재배치**.

## 반면교사
매 스텝 `.item()` 로깅.

## 학습에 쓰는 법
RL 루프의 로깅·평가·체크포인트를 별도 스레드/프로세스 그룹으로 빼고, 조건부 갱신은 텐서 마스크로.

## 출처
- https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/train/trainer.py
- https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/train/callbacks/checkpointer.py
- https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/optim/skip_step_optimizer.py
- https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/launch/reorder_ranks_in_gcp.py
