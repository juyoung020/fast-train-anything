# 카운터 기반 Philox/Threefry 난수(키+카운터, 상태 저장 없음) (`counter-based-rng`)

- 분류: `verification`
- 병목: `correctness-risk`, `memory-bandwidth`
- 사용 저장소: 2개

다른 이름: 이름별 결정적 시드(sha256) + 장치 틱 카운터로 그래프 안전 난수 / 카운터 기반 Philox/Threefry 난수(키+카운터, 상태 저장 없음)

## 사례

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- 근거: [nexus_uav/_src/core/seedtree.py · SeedTree.seed_for](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/seedtree.py), [docs/design/execution.md · sensor noise must dither per replay](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/design/execution.md)
- 학습에 쓰는 법: 그래프 캡처된 환경에서 도메인 랜덤화·센서 노이즈를 시드+장치 카운터 기반으로 만들면 재생마다 다르면서도 재현 가능하다
- 함정: 파이썬 hash()는 솔트가 있어 실행마다 달라지므로 hashlib 사용

```
def seed_for(self, name: str) -> int:
    digest = hashlib.sha256(f"{self.seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:4], "little")
```

### [inducer/pyopencl](../../analyses/inducer__pyopencl.md)

- 근거: [pyopencl/clrandom.py · PhiloxGenerator, Random123GeneratorBase](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/clrandom.py), [pyopencl/cl/pyopencl-random123/philox.cl · (Philox)](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/cl/pyopencl-random123/philox.cl)
- 학습에 쓰는 법: 개체별 (시드, 스텝) 카운터로 난수를 만들어 RNG 상태 버퍼 없이 재현 가능한 병렬 리셋·잡음
- 함정: 카운터 관리(counter_max 넘김)를 호출자가 책임

