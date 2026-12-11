# 개체군 전체를 한 번에 평가(벡터화 Problem), 원소별은 starmap/joblib/GPU 러너로 (`vectorized-population-eval`)

- 분류: `vectorization`
- 병목: `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- 근거: [pymoo/core/problem.py · Problem._evaluate_vectorized / _evaluate_elementwise / elementwise_runner](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/core/problem.py), [docs/source/parallelization/gpu.md · GPU Acceleration](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/docs/source/parallelization/gpu.md)
- 학습에 쓰는 법: 진화 전략으로 정책·하이퍼파라미터를 찾을 때 개체군 전체를 배치 환경 한 번의 롤아웃으로 평가한다.
- 함정: JAX 는 float64 설정을 켜지 않으면 결과가 달라짐(gpu.md IMPORTANT)
- 함정: 세대마다 CPU↔GPU 복사 — 평가가 가벼우면 PCIe 비용이 지배(추정)

```
x = torch.from_numpy(x)
if torch.cuda.is_available(): x = x.cuda()
f = torch.sum(torch.pow(x, 2), dim=1)
out["F"] = f.detach().cpu().clone().numpy()
```

