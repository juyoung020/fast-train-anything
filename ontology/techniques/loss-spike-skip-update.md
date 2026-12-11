# 손실·기울기 노름의 z-score 이상치면 해당 스텝 갱신을 건너뜀 (`loss-spike-skip-update`)

- 분류: `training-loop`
- 병목: `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [train_gpt2.cu · skip_update_lossz / skip_update_gradz](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu), [llmc/outlier_detector.h · OutlierDetector](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/outlier_detector.h)
- 학습에 쓰는 법: 긴 사전학습·RL에서 드문 폭주 배치가 파라미터를 망치지 않게 하는 값싼 안전장치.
- 함정: 기본 0(꺼짐).

