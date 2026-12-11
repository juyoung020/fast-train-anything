# 모든 스레드가 같은 주소에 atomic_add 하던 야코비안을 (점×장애물) 버퍼에 각자 고유 칸으로 쓰고 array_sum(axis=1) 로 축소 (`materialize-then-reduce-over-atomics`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [leggedrobotics/foci](../../analyses/leggedrobotics__foci.md)

- 근거: [src/environment/convolution.py · kernel_jacobian_static](https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/environment/convolution.py)
- 효과: claim: ~19x faster than atomic accumulation; source: src/environment/convolution.py; conditions: num_points=1, 약 57만 장애물
- 학습에 쓰는 법: 출력 칸이 적고 기여 스레드가 수십만이면(보상 합산·손실 집계) 원자 누적 대신 중간 버퍼+트리 축소가 훨씬 빠르다.
- 함정: 버퍼 = 점×장애물×12 B (1 점 6.5 MB, 25 점 160 MB) — 커지면 원자 연산으로 돌아가지 말고 장애물을 청크로 나눌 것

```
Thread grid: (num_points, num_obstacles). Each thread owns a unique
(m, n) slot in `grad_means` -- no atomics, no contention. The caller
reduces over n (see _JacobianStatic.eval).
...
num_obstacles threads races to add into the SAME memory location --
measured ~19x slower than materialising the full (num_points,
num_obstacles) buffer and reducing it with wp.utils.array_sum(axis=1).
```

