# 두 구현을 번갈아 앞뒤로 붙여 재고, 쌍별 비율의 중앙값·범위로 보고 (`interleaved-paired-timing`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [benchmarks/native_backend.py · _pairs](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/native_backend.py)
- 학습에 쓰는 법: 학습 속도 A/B를 공유 GPU/CPU에서 잴 때 블록 단위가 아니라 교차 쌍으로 재고 비율 중앙값 보고.
- 함정: 대체 경로를 네이티브인 척 재지 않도록 컴파일러 없으면 참조 시간만 기록

```
Timing the two backends in separate blocks was the first version, and on a machine that is
also running other work it produced speedups that disagreed with themselves by a factor of four
Interleaving them pairs every C measurement with an adjacent NumPy one
```

