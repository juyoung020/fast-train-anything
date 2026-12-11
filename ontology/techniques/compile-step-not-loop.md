# 적분 한 스텝만 torch.compile(dynamic=False), 지평선 루프는 파이썬에 두어 커리큘럼에도 재컴파일 없음 (`compile-step-not-loop`)

- 분류: `jit-compilation`
- 병목: `launch-overhead`, `python-overhead`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- 근거: [wingjepa/models/physics.py · PhysicsHead.compile_step](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/wingjepa/models/physics.py)
- 학습에 쓰는 법: 지평선·롤아웃 길이를 키우는 커리큘럼 학습에서 미분 가능한 시뮬 스텝만 컴파일하면 모양이 고정돼 재컴파일 없이 수백 개 작은 연산을 융합한다.
- 함정: 첫 스텝에 컴파일 시간이 들어가므로 측정에서 따로 보고(bench_compile)
- 함정: GPU 에서 torch.compile 이 실패할 수 있어 벤치가 실패를 허용하고 일반 GPU 속도를 남김

```
def compile_step(self):
    """Compile one integration step (RK4 stages, prior, Newton-Euler) into fused kernels with
    torch.compile. The step is otherwise a few hundred tiny tensor operations, whose fixed cost
    dominates the training time. Only the step is compiled, not the loop over the horizon, so the
    curriculum (horizon growing during training) does not trigger recompilations."""
    self._step = torch.compile(self.step, dynamic=False)
```

