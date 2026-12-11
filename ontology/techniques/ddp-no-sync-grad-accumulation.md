# 기울기 누적 중간 스텝은 DDP no_sync 로 all-reduce 생략 (`ddp-no-sync-grad-accumulation`)

- 분류: `parallelism-data`
- 병목: `communication`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · main (should_update_weights, model.no_sync)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: 큰 유효 배치를 여러 마이크로배치로 나눌 때 마지막 마이크로배치에서만 통신한다.
- 함정: 에폭 끝 자투리 그룹은 accumulation_group_size 로 나눠야 평균이 맞다(코드가 처리함).

```
sync_context = contextlib.nullcontext()
if not should_update_weights:
    sync_context = model.no_sync()
with sync_context:
    ...
    scaled_loss = loss / accumulation_group_size
    scaled_loss.backward()
```

