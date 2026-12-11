# mdolab/pyoptsparse

- 커밋 `bf14b601`, Python+Fortran 래퍼, LGPL-3.0, 별 272. 제약 비선형 최적화 공통 인터페이스(SNOPT, IPOPT, SLSQP, NSGA2 …).
- relevance: partial — 시뮬 기반 설계·식별 최적화에서 평가 수와 선형대수 비용을 줄이는 재료.

## 속도 주장
없음.

## 기법
| id | 위치 | 요점 |
|---|---|---|
| `sparse-jacobian-wrt` | `pyOpt_optimization.py::addConGroup` | 제약별 wrt + coo/csr 고정 패턴 |
| `linear-constraint-separation` | `addConGroup(linear=True)`, `pySNOPT.py`(nnCon) | 선형 제약은 콜백·차분 제외 |
| `objective-memo-cache` | `pyOpt_optimizer.py::_masterFunc2` | 같은 x(EPS 허용)면 함수값 재사용, x 바뀌면 기울기 캐시 비움 |
| `history-hotstart-replay` | `_setHistory`, `_masterFunc` | 이전 이력을 callCounter 순서로 재생, x 불일치 시 실평가 |
| `parallel-fd-gradient` | `pyOpt_gradient.py` | `mydvs = range(rank, ndvs, size)`, `Reduce(SUM)`, 복소스텝 |
| `decision-variable-scaling` | `addVar(scale)` | 조건수 개선 |
| `solver-warm-start` | `pySNOPT.py` | Start=Hot + restartDict |

```python
self.mydvs = list(range(self.comm.rank, ndvs, self.comm.size))
gobj[i] = np.imag(fobj_ph) / np.imag(sensStep)  # complex step
self.comm.Reduce(gobj.copy(), gobj, op=MPI.SUM, root=0)
```

## 함정
- 핫스타트는 최적화기가 결정적일 때만 끝까지 재생됨.
- 희소 패턴은 최적화 중 바뀌면 안 됨.

## 검증
- `pyoptsparse/testing/pyOpt_testing.py` 공통 테스트 틀(최적화기별 해·민감도 대조).

## 반면교사
- 내장 FD는 순차 루프 — MPI 없이면 변수 수만큼 시뮬.

## 출처
- https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimizer.py
- https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_gradient.py
- https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimization.py
- https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pySNOPT/pySNOPT.py
- https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_history.py
