# learnsyslab/safe-control-gym

- 분야: 안전 제어 벤치마크 (CartPole, Quadrotor) / PyBullet + CasADi 기호 모델 (CPU)

## 속도 주장
- quadrotor 1000 Hz에서 실시간 9.28× → 약 9,300 스텝/s (CPU, README)
- gym-pybullet-drones 1000 Hz 수치(21.5×)도 이 README에 함께 있음

## 의미
- CPU PyBullet 계열. 처리량보다 안전 제약·기호 모델(CasADi) 제공이 목적
