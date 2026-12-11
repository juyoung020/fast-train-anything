# 유한차분·복소스텝 기울기를 설계변수 라운드로빈으로 MPI 분할 (`parallel-fd-gradient`)

- 분류: `differentiation`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- 근거: [pyoptsparse/pyOpt_gradient.py · Gradient.__init__ (mydvs = range(rank, ndvs, size)) / __call__ (comm.Reduce MPI.SUM)](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_gradient.py)
- 학습에 쓰는 법: 미분 불가 블랙박스 시뮬의 기울기는 변수별 평가를 프로세스로 나누고, 복소수 지원 코드는 복소스텝으로 차분 오차 없이 계산.
- 함정: 상대 스텝(fdr/cdr)은 max(|h·x|, h) — 변수 스케일이 나쁘면 고정 스텝이 무의미(코드 주석)
- 함정: 실패 플래그는 LOR allreduce 로 하나라도 실패하면 전체 실패

```
self.mydvs = list(range(self.comm.rank, ndvs, self.comm.size))
...
gobj[i] = np.imag(fobj_ph) / np.imag(sensStep)   # complex step
self.comm.Reduce(gobj.copy(), gobj, op=MPI.SUM, root=0)
```

