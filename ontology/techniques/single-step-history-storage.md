# SMC 중간 세대 기록을 버리고 마지막 세대만 메모리에 유지 (`single-step-history-storage`)

- 분류: `postprocessing-reduction`
- 병목: `memory-capacity`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [nasa/pysips](../../analyses/nasa__pysips.md)

- 근거: [pysips/sampler.py · _SingleStepStorage.save_step](https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/sampler.py)
- 학습에 쓰는 법: 진화·SMC·리플레이 같은 개체군 기반 학습에서 필요한 마지막 상태만 들고 가고 이력은 스칼라(phi 등)만 남겨 메모리 증가를 막는다.
- 함정: 중간 개체군을 버리므로 진단·재개가 필요하면 PickleStorage 체크포인트 경로를 써야 한다

```
def save_step(self, step):
    self._step_list = [step]
    self._phi_sequence.append(step.attrs["phi"])
```

