# 파이프라인 슬롯을 Frontend·Bad Speculation·Backend(Memory/Core)·Retiring으로 계층 분해해 병목 가지를 따라 내려감 (`topdown-microarch-analysis`)

- 분류: `diagnose`
- 병목: `branch-divergence`, `cache-miss`, `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [andikleen/pmu-tools](../../analyses/andikleen__pmu-tools.md)

- 근거: [spr_server_ratios.py · Frontend_Bound, Bad_Speculation, Backend_Bound, Memory_Bound, DRAM_Bound, Core_Bound, Ports_Utilization, Retiring](https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/spr_server_ratios.py), [toplev.py · --drilldown, --only-bottleneck](https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/toplev.py)
- 학습에 쓰는 법: CPU 환경 시뮬이 느릴 때 Memory_Bound→DRAM_Bound면 데이터 배치(SoA·압축), Core_Bound→Ports면 의존성 사슬·벡터화, Bad_Speculation이면 분기 제거
- 함정: 비율 파일은 CPU 세대마다 다름(SPR·ICX·ADL P/E 코어 별도) — 하이브리드 CPU에선 코어 종류 이동 금지
- 함정: 각 노드에 임계값(예 Backend > 0.2)이 있어 넘는 가지만 '병목'으로 강조

```
class Backend_Bound:
    level = 1; domain = "Slots"; sample = ['TOPDOWN.BACKEND_BOUND_SLOTS']
    def compute(self, EV):
        self.val = (EV("PERF_METRICS.BACKEND_BOUND", 1) / EV("TOPDOWN.SLOTS", 1)) / PERF_METRICS_SUM(self, EV, 1) \
            if topdown_use_fixed else EV("TOPDOWN.BACKEND_BOUND_SLOTS", 1) / SLOTS(self, EV, 1)
        self.thresh = (self.val > 0.2)
```

