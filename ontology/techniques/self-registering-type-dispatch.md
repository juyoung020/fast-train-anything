# defaultdict.__missing__ 로 처음 본 타입만 검사해 처리기를 등록, 이후 같은 타입은 dict 조회 한 번(정적 메서드로 바인딩 비용 제거) (`self-registering-type-dispatch`)

- 분류: `jit-compilation`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- 근거: [pyomo/repn/util.py · BeforeChildDispatcher.__missing__ / register_dispatcher, ExitNodeDispatcher](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/repn/util.py)
- 학습에 쓰는 법: 파이썬 쪽 이질적 객체 트리(관측 구성, 보상 항목)를 순회할 때 isinstance 사슬 대신 타입→함수 캐시

```
def __missing__(self, key):
    return self.register_dispatcher
# As the callback is added to the dict, no type will incur the overhead of
# register_dispatcher more than once.
```

