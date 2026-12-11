# coord check — 폭을 바꿔가며 몇 스텝 학습 후 층별 활성값 평균 크기(l1)가 폭에 무관한지 그려 매개변수화 버그 검출 (`coord-check-verification`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [microsoft/mup](../../analyses/microsoft__mup.md)

- 근거: [mup/coord_check.py · get_coord_data](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/coord_check.py), [mup/coord_check.py · _record_coords](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/coord_check.py)
- 학습에 쓰는 법: 폭 확장 실험 전에 수 분 만에 스케일링 버그를 잡는 '기울기 검사' 같은 사전 점검.
- 함정: 실제보다 큰 lr 로 검사해야 폭발 문제가 드러남(README)
- 함정: 같은 모듈을 forward 에서 여러 번 쓰면 마지막 호출만 기록 — nn.Identity 로 구분

