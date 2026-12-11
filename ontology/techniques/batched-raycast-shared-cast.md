# 환경의 모든 라이다 빔을 한 번에 배치 교차 계산, 첫 요청 센서가 캐스트하고 나머지는 결과만 읽음 (`batched-raycast-shared-cast`)

- 분류: `contact-collision`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- 근거: [irsim/lib/algorithm/ray_cast2d_batch.py · RayCast2DBatch, scan, cast_kernel](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/lib/algorithm/ray_cast2d_batch.py)
- 학습에 쓰는 법: 다중 에이전트 RL 에서 에이전트마다 센서를 따로 계산하지 말고 스텝당 한 번 모든 빔을 배치 계산한다.
- 함정: 정적 물체 선분은 캐시, 손으로 물체를 옮기면(geometry_changed) 그 센서만 단독 캐스트
- 함정: 후보 쌍을 제한된 청크로 생성해 센서×선분 전체 행렬 메모리 회피

```
# The first lidar to ask after the environment rebuilds its geometry tree ...
# triggers one cast of all lidars of the environment; the others read their scans from that cast.
# Sensors with the same beam count are cast together.
```

