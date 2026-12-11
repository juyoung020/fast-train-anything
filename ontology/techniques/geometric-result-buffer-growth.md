# 결과 버퍼를 남은 시간 비율로 추정해 덩어리로 늘림 (`geometric-result-buffer-growth`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [simupy/simupy](../../analyses/simupy__simupy.md)

- 근거: [simupy/block_diagram.py · SimulationResult.allocate_space](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/block_diagram.py)
- 학습에 쓰는 법: 길이 모르는 궤적 기록 시 매 스텝 append 대신 예상 길이만큼 사전 할당
- 함정: np.r_ 로 연결해 매번 전체 복사

```
more_rows = int((self.tF - t) * self.t.size / (t - self.t0)) + 1
more_rows = max(min(more_rows, self.max_allocation), 1)
```

