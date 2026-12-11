# ECM 모델: max(T_OL, Σ T_nOL)로 캐시라인당 사이클 예측, 메모리 버스 활용률로 포화 코어 수 계산 (`ecm-performance-model`)

- 분류: `diagnose`
- 병목: `cache-miss`, `compute-bound`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [RRZE-HPC/kerncraft](../../analyses/RRZE-HPC__kerncraft.md)

- 근거: [kerncraft/models/ecm.py · ECM.analyze, ECMCPU.analyze (T_comp, T_RegL1)](https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/models/ecm.py)
- 학습에 쓰는 법: CPU 병렬 환경 시뮬에서 몇 코어부터 메모리 대역폭 포화인지 미리 계산해 워커 수 상한을 정한다(과다 스레드 방지)
- 함정: 모든 캐시가 코어 수에 비례해 늘어난다는 단순화(주석에서 'WRONG but good enough' 명시)
- 함정: 겹침 여부가 레벨 사이에서 왔다갔다하면 지원 안 함

```
ECM_OL, ECM_nOL = [T_comp], []          # 겹치는 부분 / 겹치지 않는 데이터 전송
... 캐시 레벨마다 'transfers overlap' 여부로 OL 또는 nOL 에 추가
self.results['total cycles'] = self._CPU.conv_cy(max(sum(ECM_nOL), *ECM_OL))
if c * T_MEM > (T_ECM + utilization[c-1] * (c-1) * T_MEM / 2): ... scaling cores = c
```

