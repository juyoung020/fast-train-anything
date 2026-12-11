# Horovod 데이터 병렬, 약한 스케일링(랭크마다 콜로케이션 점 분할) (`horovod-weak-scaling`)

- 분류: `multi-device`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- 근거: [deepxde/config.py · hvd.init(); parallel_scaling = 'weak'](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/config.py)
- 학습에 쓰는 법: 콜로케이션·샘플 수를 GPU 수에 비례해 늘리는 약한 스케일링.
- 함정: 단일 노드 가속만 지원한다고 코드 주석

