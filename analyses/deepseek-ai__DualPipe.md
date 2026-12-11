# deepseek-ai/DualPipe — 양방향 파이프라인 + 제로버블

## 개요
DeepSeek-V3 학습에 쓴 파이프라인 스케줄 참조 구현. `dualpipe/dualpipe.py`(양방향), `dualpipe/dualpipev.py`(V자, 장치 절반), `dualpipe/utils.py`(WeightGradStore).

## 버블·메모리 비교 (README)
| 방법 | 버블 | 파라미터 | 활성 | 장치 |
|---|---|---|---|---|
| 1F1B | (PP-1)(F+B) | 1× | PP | PP |
| ZB1P | (PP-1)(F+B-2W) | 1× | PP | PP |
| DualPipe | (PP/2-1)(F&B+B-3W) | 2× | PP+1 | PP |
| DualPipeV | (PP/2-1)(F&B+B-3W) | 2× | PP+1 | PP/2 |

## 기법
1. **8단계 스케줄** (`DualPipeV.step`): nF0 → nF0F1 → nB1W1F1(제로버블) → 주 단계 nF0B1F1B0(정·역 청크 겹침) → nB1F1B0 → nB1B0 → W 정리. 각 단계 반복 수가 rank 함수로 닫힌 식.
2. **정·역 청크 동시 실행** (`_forward_backward_compute_chunk`): 모듈이 `overlapped_forward_backward` 를 제공하면 한 청크의 all-to-all 동안 다른 청크 계산(MoE용). 없으면 순차.
3. **W 지연** (`WeightGradStore`): enable_zb일 때 wgrad 클로저를 큐에 넣고 `_weight_chunk` 에서 FIFO 실행.

## 검증
`examples/example_dualpipev.py` 가 비파이프라인 참조와 손실·기울기 대조.

## 학습에 쓰는 법
통신이 큰 단계(전문가 병렬, 원격 환경 호출)를 다른 마이크로배치 계산과 겹치는 스케줄 설계의 교과서. dgrad/wgrad 분리는 파이프라인이 아니어도 통신 겹침에 유용.

## 출처
- https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/README.md
- https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipev.py
- https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/utils.py
