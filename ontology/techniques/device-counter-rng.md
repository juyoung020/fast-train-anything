# 이름별 결정적 시드(sha256) + 장치 틱 카운터로 그래프 안전 난수 (`device-counter-rng`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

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

