# 분리 가능한 Poisson 연산자를 수평 FFT + 수직 3중대각(Thomas, lax.scan)으로 직접 풀이 (`separable-fft-tridiagonal-poisson`)

- 분류: `problem-structure`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- 근거: [hydrogym/jax/solvers/channel_fd.py · _DirectPoisson.solve, _DirectPoisson._tridiag](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/solvers/channel_fd.py)
- 효과: claim: BiCGStab 대비 약 10~20배; source: hydrogym/jax/solvers/channel_fd.py; conditions: 기본 fp32 direct vs BiCGStab
- 학습에 쓰는 법: 주기 경계 격자 유체·열 시뮬은 반복 풀이 대신 FFT 직접 풀이로 고정 비용·fp32 안정 확보
- 함정: 특이 영모드(상수 null space)는 별도 처리(행 교체 역행렬 + pinned 값의 양립 조건)
- 함정: 반복 BiCGStab은 fp32에서 breakdown → 조합 자체를 거부

```
rhat = jnp.fft.fft2(r, axes=(0, 1))
d = self.diag0[None, None, :] + self.lam[:, :, None]
sol = self._tridiag(d, rhat)
zero_mode = self.tz_inv @ rhat[0, 0, :].at[0].set(0.0)
```

