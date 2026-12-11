# 시뮬을 일시정지 상태로 두고 RL 스텝마다 WorldControl multi_step N 물리스텝 진행 (`paused-lockstep-multistep`)

- 분류: `training-loop`
- 병목: `correctness-risk`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JacopoPan/aerial-autonomy-stack](../../analyses/JacopoPan__aerial-autonomy-stack.md)

- 근거: [simulation/simulation_ws/src/zmq_bridge_cpp/src/zeromq_bridge.cpp · ZMQBridge::step_gazebo](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/simulation/simulation_ws/src/zmq_bridge_cpp/src/zeromq_bridge.cpp), [aas-gym/src/aas_gym/aas_env.py · AASEnv.__init__ (START_AS_PAUSED, RTF=0.0)](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/aas-gym/src/aas_gym/aas_env.py)
- 학습에 쓰는 법: 오토파일럿 SITL 이 낀 고충실 환경에서도 결정적 스텝 경계를 얻어 RL 의 행동-관측 정렬을 보장한다.
- 함정: Betaflight SITL 은 Gazebo 와 락스텝이 아니어서 지원 거부(aas_env.py ValueError)
- 함정: /clock 콜백+condition_variable 로 목표 시뮬시간 도달을 기다림 - 스텝 완료 판정을 시간으로
- 함정: RTF=0 이어도 simulation.yml 에서 15배로 상한(주석)

```
gz::msgs::WorldControl req;
req.set_pause(true);
req.set_multi_step(static_cast<unsigned int>(step_size_));
...
target_time = current_sim_time_ + (step_size_ * physics_dt_) - 0.0001;
```

