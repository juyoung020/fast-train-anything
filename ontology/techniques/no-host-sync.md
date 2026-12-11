# 최대 64 스텝 묶음 제출, 발산 검사는 묶음 끝에서, 팬 피드백은 장치에서 (`no-host-sync`)

- 분류: `launch-sync`
- 병목: `host-sync`, `launch-overhead`, `pcie-transfer`
- 사용 저장소: 4개

다른 이름: epsilon 을 0-d 텐서로 받아 float() 동기화 회피 / 스텝 중 .numpy()/.item()/.cpu() 금지, 지표·최대 접촉 수는 장치에 누적 후 주기적으로 읽기, wp.to_torch 제로카피 / 스텝마다 .item() 대신 GPU 누적 후 에폭당 1회 읽기 / 최대 64 스텝 묶음 제출, 발산 검사는 묶음 끝에서, 팬 피드백은 장치에서

## 사례

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/preconditioner/matrix_functions.py · _matrix_perturbation](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py)
- 학습에 쓰는 법: 옵티마이저 내부의 숨은 .item()/비교를 찾아 텐서 연산으로 바꾼다.
- 함정: 텐서 epsilon 을 0 과 비교만 해도 동기화 — 빠른 경로는 파이썬 리터럴 0 일 때만

```
if isinstance(epsilon, (int, float)) and epsilon == 0: return A
return A + epsilon * identity if isinstance(epsilon, Tensor) else A.add(identity, alpha=epsilon)
```

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · main (train_loss_gpu, training_losses_gpu)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: RL/지도 학습 로그 지표(손실·리턴)를 장치 텐서에 누적하고 로그 주기에만 한 번 읽는다.
- 함정: linf 같은 최대값 지표는 torch.maximum 으로 장치에서 누적해야 한다.

```
# Training metrics are accumulated on-GPU during the epoch and
# copied to the host exactly once (after the step loop). This
# avoids a device->host sync on every step, which otherwise
# stalls the pipeline. Values are identical to the per-step sum.
train_loss_gpu += losses["l1-sum"]
...
train_loss = train_loss_gpu.item()
```

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Keep per-step data on the device](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 보상·관측을 제로카피 텐서 뷰에서 계산하고, 통계는 장치 누적 후 N 스텝마다 읽는다.
- 함정: viewer.log_contacts 는 호스트에서 접촉 수를 읽음 — 필요할 때만

```
Custom per-step logic, such as filtering contacts, computing rewards, or applying controls, runs best
as Warp kernels, or as PyTorch or JAX operations on zero-copy views from warp.to_torch or warp.to_jax
```

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [docs/manual/fluid/gpu.md · Limitations (instability noticed at the end of a chunk of up to 64 steps); fan_partials/fan_update](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md), [crates/lbm/src/backend.rs · Backend::advance](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/src/backend.rs)
- 학습에 쓰는 법: RL 환경 스텝을 K개씩 묶어 장치에서 돌리고 종료·발산 판정은 묶음 끝 플래그로 한 번만 읽는다.
- 함정: 1만 스텝 미만 실행은 매 스텝 힘 이력을 리드백해 한 제출당 한 스텝 → 처리량이 표의 수치에 한참 못 미침(문서 명시).

