# 이산 하위시스템 최소 dt 를 연속 적분기의 max_step 으로 (`min-discrete-dt-as-max-step`)

- 분류: `problem-structure`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [simupy/simupy](../../analyses/simupy__simupy.md)

- 근거: [simupy/block_diagram.py · self.dt = np.min(self.dts[self.dts != 0.0]); integrator_options['max_step'] = self.dt](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/block_diagram.py)
- 학습에 쓰는 법: 제어 주기와 물리 적분을 섞을 때 적응 스텝이 제어 갱신을 건너뛰지 않도록

