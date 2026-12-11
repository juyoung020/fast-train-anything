# 렌더링은 물리보다 낮은 주기로만 (`decimated-rendering`)

- 분류: `training-loop`
- 병목: `pcie-transfer`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [tayalmanan28/MuJoCo-Tutorial](../../analyses/tayalmanan28__MuJoCo-Tutorial.md)

- 근거: [tutorial/07_mjx.ipynb · if i % 5 == 0: mjx.get_data_into(...)](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/07_mjx.ipynb), [tutorial/10_troubleshooting.ipynb · Don't render every step — render at 30-60 fps only](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/10_troubleshooting.ipynb)
- 학습에 쓰는 법: 학습 중 시각화·GPU→CPU 전송은 N 스텝마다만

