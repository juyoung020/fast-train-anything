# 스칼라 기호(SX) 그래프로 스칼라 위주 연산 가속 (`scalar-expression-graph-sx`)

- 분류: `jit-compilation`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- 근거: [docs/source/under-the-hood.md · Symbolic types: MX and SX](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/docs/source/under-the-hood.md), [src/archimedes/_core/_function/_compile.py · FunctionCacheBase.__init__ (kind)](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_compile.py)
- 학습에 쓰는 법: 동역학 RHS 처럼 스칼라 연산 위주인 함수는 SX 로, 그것을 부르는 바깥(적분·추정)은 MX 로 나눈다
- 함정: SX 는 보간·ODE·최적화 노드 불가, SX/MX 섞기는 오류가 잦음

```
# SX produces scalar symbolic arrays ... can produce highly efficient code,
# but is limited to a subset of possible operations (no interpolation)
# MX ... embed interpolation, ODE solves, optimization solves ... may not be as fast as SX
@arc.compile(kind="SX")
```

