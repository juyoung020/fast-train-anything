# OpenMDAO 컴포넌트의 행렬 없는 편미분을 JAX jvp/vjp로 제공(compute_jacvec_product) (`jax-jvp-vjp-in-mdo-component`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [UIUC-ESDL/SPI2py](../../analyses/UIUC-ESDL__SPI2py.md)

- 근거: [src/SPI2py/API/projection.py · ProjectMDBDComponent.compute_jacvec_product](https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/API/projection.py)
- 학습에 쓰는 법: 큰 출력(격자 밀도) 컴포넌트는 Jacobian 조립 없이 JVP/VJP만 제공
- 함정: 매 호출마다 jnp.array 변환·np.asarray 반환으로 호스트-장치 왕복

