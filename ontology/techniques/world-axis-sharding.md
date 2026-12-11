# 케이스 입력 배열을 1차원 디바이스 메시에 NamedSharding 으로 분배 (`world-axis-sharding`)

- 분류: `multi-device`
- 병목: `low-occupancy`, `memory-capacity`
- 사용 저장소: 2개

다른 이름: 월드 축 NamedSharding, 모델 파라미터는 복제 / 케이스 입력 배열을 1차원 디바이스 메시에 NamedSharding 으로 분배

## 사례

### [ImperialCollegeLondon/FENIAX](../../analyses/ImperialCollegeLondon__FENIAX.md)

- 근거: [feniax/systems/intrinsicShard.py · IntrinsicShardSystem.solve (Mesh(create_device_mesh((jax.device_count(),)), ('x')), device_put(..., NamedSharding(mesh, P('x'))))](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/intrinsicShard.py), [feniax/feniax_shardmain.py · main(device_count) → XLA_FLAGS=--xla_force_host_platform_device_count](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/feniax_shardmain.py)
- 학습에 쓰는 법: 환경 배치 축을 GPU 여러 장(또는 CPU 코어)에 나눠 통신 없이 병렬 실행한다.
- 함정: CPU 에서는 xla_force_host_platform_device_count 로 가짜 디바이스를 만들어 코어 병렬 — jax import 전에 설정해야 함

```
self.mesh = Mesh(devices=mesh_utils.create_device_mesh((jax.device_count(),)), axis_names=('x'))
xshard = jax.device_put(self.xpoints, NamedSharding(self.mesh, P('x')))
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- 근거: [crazyflow/sim/sharding.py · world_mesh / placement (PartitionSpec(WORLD_AXIS) vs PartitionSpec())](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sharding.py)
- 학습에 쓰는 법: 독립 월드는 통신 없이 장치에 나눈다.

