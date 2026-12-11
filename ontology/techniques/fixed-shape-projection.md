# 물체가 움직여도 배열 모양이 고정되도록 전 격자에 커널 적용(위상 변화 없는 미분 가능 투영) (`fixed-shape-projection`)

- 분류: `jit-compilation`
- 병목: `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [UIUC-ESDL/SPI2py](../../analyses/UIUC-ESDL__SPI2py.md)

- 근거: [src/SPI2py/models/projection/projection.py · project_component](https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/models/projection/projection.py)
- 학습에 쓰는 법: 개체 위치에 따라 바뀌는 이웃 목록 대신 고정 크기 브로드캐스트로 jit 재컴파일 방지
- 함정: 활성 영역만 계산하는 것보다 연산량 증가(모양 고정과 맞교환)

```
# Apply the kernel to all grid elements. This keeps projection shapes fixed
# as objects translate and rotate, which is friendlier to JAX/OpenMDAO.
```

