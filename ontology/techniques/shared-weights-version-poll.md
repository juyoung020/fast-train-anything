# 공유 메모리 정책 버전 번호만 폴링해 바뀔 때만 가중치 복사 (`shared-weights-version-poll`)

- 분류: `data-pipeline`
- 병목: `host-sync`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- 근거: [sample_factory/algo/utils/model_sharing.py · ParameterClientGpu.ensure_weights_updated (latest_policy_version < server_policy_version)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/model_sharing.py)
- 학습에 쓰는 법: 추론 프로세스가 매 스텝 가중치를 받지 않고 버전 정수 비교만으로 갱신 여부 판단
- 함정: 공유 CUDA 텐서 종료 시 경고(주석의 TODO)

```
if self.latest_policy_version < server_policy_version and self._shared_model_weights is not None:
    self._actor_critic.load_state_dict(self._shared_model_weights)
```

