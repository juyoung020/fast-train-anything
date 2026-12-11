# 독립 빌드 K 개를 한 launch 로 (`launch-coalescing`)

- 분류: `divergence`
- 병목: `launch-overhead`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/cuda/parlaunch.py · build_parallel](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/parlaunch.py), [gradsolve/cuda/onelaunch.py · build_onelaunch](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/onelaunch.py)
- 학습에 쓰는 법: 서로 다른 환경 종류를 하나의 커널 launch 로 묶어 가장 느린 개체 대기를 한 번만 치른다.

```
two launches cost the sum of their slowest trajectories; one launch costs about the larger
```

