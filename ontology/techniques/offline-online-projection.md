# 파라미터 아핀 분해 연산자를 기저에 미리 투영(오프라인)해 온라인은 작은 밀집 계산만 (`offline-online-projection`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pymor/pymor](../../analyses/pymor__pymor.md)

- 근거: [src/pymor/algorithms/projection.py · project / ProjectRules.action_LincombOperator](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/projection.py), [src/pymor/algorithms/preassemble.py · preassemble](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/preassemble.py)
- 학습에 쓰는 법: 고충실 PDE/구조 시뮬을 RL 환경에 넣을 때 파라미터 아핀 항을 오프라인 투영해 스텝당 비용을 축소 차원으로 만든다.
- 함정: 비아핀 비선형 연산자는 투영해도 온라인에 전체 차원 평가가 남음 -> EI 필요

```
def preassemble(obj):
    """Preassemble non-parametric operators.
    If `obj` is a non-parametric |Operator|, return `obj.assemble()` ..."""
```

