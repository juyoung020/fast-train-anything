# 매 스텝 쿼럼(라이트하우스 하트비트)으로 복제 그룹 구성을 바꾸고, 쿼럼 계산은 정방향과 겹쳐 비동기로 (`per-step-fault-tolerant-quorum`)

- 분류: `multi-device`
- 병목: `gpu-idle`, `host-sync`, `straggler`
- 사용 저장소: 1개

## 사례

### [meta-pytorch/torchft](../../analyses/meta-pytorch__torchft.md)

- 근거: [src/lighthouse.rs · Lighthouse quorum](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/src/lighthouse.rs), [torchft/manager.py · Manager.start_quorum / _async_quorum (use_async_quorum=True, ThreadPoolExecutor max_workers=1)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/manager.py)
- 학습에 쓰는 법: 수백 GPU 이상에서 한 노드 고장 때 전체 재시작(체크포인트 로드) 대신 그 그룹만 빼고 다음 스텝 계속.
- 함정: 복제 차원(DDP/HSDP의 replicate 축)에서만 장애 허용, 샤드 축 안의 고장은 그 그룹 전체가 빠진다
- 함정: should_commit 투표가 모두 성공해야 optimizer.step 적용 — 실패 스텝은 버림

```
use_async_quorum: whether to run the quorum asynchronously during the forward pass
self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="async_quorum")
```

