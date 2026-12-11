# 환경 send/recv 를 XLA 커스텀 콜로 등록해 jax.jit 루프 안에서 호출 (`xla-custom-call-env`)

- 분류: `jit-compilation`
- 병목: `host-sync`, `python-overhead`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: envpool 의 xla() 핸들로 env.step 을 jax 함수로 받아 롤아웃 전체를 jit / 환경 send/recv 를 XLA 커스텀 콜로 등록해 jax.jit 루프 안에서 호출

## 사례

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- 근거: [envpool/core/xla.h · XlaSend / XlaRecv, GpuBufferToArray (CopyDeviceToHostAsync)](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/xla.h)
- 학습에 쓰는 법: CPU 시뮬레이터라도 jax.lax.fori_loop/scan 롤아웃 안에 넣어 파이썬 루프·디스패치 오버헤드를 제거
- 함정: 컨테이너 타입·동적 차원 스펙이 있으면 XLA 인터페이스 비활성(HasContainerType, HasDynamicDim)
- 함정: 환경 자체는 CPU 이므로 GPU 정책이면 매 스텝 D2H/H2D 복사는 남는다

```
envpool::cuda_driver::Api().CopyDeviceToHostAsync(
    ret.Data(), buffer, ret.size * ret.element_size, stream);
```

### [vwxyzjn/cleanrl](../../analyses/vwxyzjn__cleanrl.md)

- 근거: [cleanrl/ppo_atari_envpool_xla_jax_scan.py · envs.xla() 반환 step_env, step_env_wrappeed](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax_scan.py)
- 학습에 쓰는 법: CPU 시뮬을 쓰면서도 정책·저장·GAE 를 하나의 jit 경계 안에
- 함정: 에피소드 통계도 jax 상태(episode_stats)로 carry 해야 루프 밖 파이썬이 필요 없음

```
handle, recv, send, step_env = envs.xla()
def step_env_wrappeed(episode_stats, handle, action):
    handle, (next_obs, reward, next_done, info) = step_env(handle, action)
```

