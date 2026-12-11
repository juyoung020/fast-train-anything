# 해시 주소가 forward 전에 정해지므로 표를 호스트 메모리에 두고 비동기 프리페치 (`deterministic-address-host-offload`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `pcie-transfer`
- 사용 저장소: 2개

다른 이름: 입력 토큰만으로 주소가 정해지는 Engram 표를 호스트 메모리(RDMA 등록)에 두고 forward 시작에 단방향 RDMA 읽기로 백그라운드 전송 / 해시 주소가 forward 전에 정해지므로 표를 호스트 메모리에 두고 비동기 프리페치

## 사례

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- 근거: [doc/inference_deployment_qa.md · How is Engram deployed?](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md), [deepinfer/model_executor/models/v4_modules/engram.py · engram](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/model_executor/models/v4_modules/engram.py)
- 효과: claim: 100B 파라미터 표 호스트 오프로드 오버헤드 < 3%; source: https://arxiv.org/abs/2601.07372; conditions: 논문
- 학습에 쓰는 법: 주소를 미리 알 수 있는 큰 테이블(임베딩, 룩업)은 호스트에 두고 앞층 계산 동안 프리페치.

### [deepseek-ai/Engram](../../analyses/deepseek-ai__Engram.md)

- 근거: [README.md · System Efficiency](https://github.com/deepseek-ai/Engram/blob/fb7f84a21f91223715394a33a1dc24bbfb7f788e/README.md)
- 효과: claim: 100B 표 오프로드 오버헤드 < 3%; source: https://arxiv.org/abs/2601.07372; conditions: 논문
- 학습에 쓰는 법: 큰 임베딩을 HBM 밖에 둔다.

