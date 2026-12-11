# update_period 스텝/시간마다 ThreadPoolExecutor(1) 로 파라미터를 비동기 요청, 도착하면 교체(액터는 기다리지 않음) (`async-periodic-param-pull`)

- 분류: `thread-sync-reduction`
- 병목: `communication`, `host-sync`
- 사용 저장소: 1개

## 사례

### [google-deepmind/acme](../../analyses/google-deepmind__acme.md)

- 근거: [acme/jax/variable_utils.py · VariableClient.update(wait=False), _async_request](https://github.com/google-deepmind/acme/blob/59d9a6769d9b082c636186e14fa27a557eca0703/acme/jax/variable_utils.py)
- 학습에 쓰는 법: 액터 정책 갱신이 롤아웃을 멈추지 않게

