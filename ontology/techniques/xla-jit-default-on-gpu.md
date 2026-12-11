# TF 백엔드에서 GPU 있으면 XLA jit_compile 자동 켬, JAX 는 학습 스텝 jax.jit (`xla-jit-default-on-gpu`)

- 분류: `jit-compilation`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- 근거: [deepxde/config.py · xla_jit = bkd.is_gpu_available()](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/config.py), [deepxde/model.py · @tf.function(jit_compile=config.xla_jit) / @jax.jit](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/model.py)
- 학습에 쓰는 법: 작은 MLP 학습 스텝은 커널 실행 오버헤드가 지배하므로 스텝 전체 jit 를 기본값으로.
- 함정: Horovod 사용 시 xla_jit 끔(config.py 조건)

