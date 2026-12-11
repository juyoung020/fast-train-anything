# 출력(readout)층과 query 를 0 으로 초기화 (`zero-init-readout`)

- 분류: `optimizer-design`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [microsoft/mup](../../analyses/microsoft__mup.md)

- 근거: [mup/layer.py · MuReadout(readout_zero_init)](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/layer.py)
- 학습에 쓰는 법: 폭이 커질수록 초기 출력이 0 에 가까워야 μP 극한과 맞는다 — 정책 헤드 0 초기화와도 일맥.
- 함정: README: 어텐션 대칭성 깨기가 필요하면 상대 위치 바이어스를 0 이 아닌 분산으로 초기화

