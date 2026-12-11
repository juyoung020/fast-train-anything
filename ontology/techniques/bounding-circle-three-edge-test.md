# 원형 물체는 외접원 교차 먼저, 바깥에서 들어오면 진입각 주변 다각형 변 3개만 검사(정리로 증명) (`bounding-circle-three-edge-test`)

- 분류: `contact-collision`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- 근거: [irsim/lib/algorithm/ray_cast2d_batch.py · _circle_crossings (모듈 docstring 'Why three edges are enough')](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/lib/algorithm/ray_cast2d_batch.py)
- 학습에 쓰는 법: 레이-물체 교차에서 경계 원 검사로 대부분을 거르고 정확 검사는 국소 몇 변으로 줄인다.
- 함정: 꼭짓점 정확 통과는 애매 → 단독 경로

