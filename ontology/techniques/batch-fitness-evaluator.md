# 알고리즘과 분리된 배치 적합도 평가기(bfe) — 결정벡터 묶음을 한 번에 프로세스 풀로 (`batch-fitness-evaluator`)

- 분류: `cpu-parallel`
- 병목: `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [esa/pygmo2](../../analyses/esa__pygmo2.md)

- 근거: [pygmo/_py_bfes.py · mp_bfe.__call__](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_py_bfes.py)
- 학습에 쓰는 법: CMA-ES 등 세대 단위 후보를 GPU 배치 평가기(벡터화 환경 롤아웃)로 넘기는 인터페이스 설계 참고 — 알고리즘은 bfe 만 바꾸면 병렬 방식이 바뀐다.
- 함정: dv 하나당 작업 하나라 적합도가 싸면 pickle·IPC 가 지배 → chunksize 를 지정해야 한다.
- 함정: 문제 객체가 dv 마다 함께 전송된다(사전 직렬화 바이트지만 크기만큼 IPC).

```
pprob = pickle.dumps(prob)          # 문제는 한 번만 직렬화
async_args = [(pprob, pickle.dumps(dv)) for dv in dvs]
ret = mp_bfe._pool.map_async(_mp_ipy_bfe_func, async_args, chunksize=self._chunksize)
fvs = np.array([pickle.loads(fv) for fv in ret.get()])
```

