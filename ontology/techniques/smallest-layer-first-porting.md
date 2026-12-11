# GPU 이식은 가속 모드→네이티브 라이브러리→직접 커널 순으로 가장 덜 침습적인 층부터, GPU 네이티브 프레임워크 코드는 그 안에서 최적화 (`smallest-layer-first-porting`)

- 분류: `diagnose`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [K-Dense-AI/scientific-agent-skills](../../analyses/K-Dense-AI__scientific-agent-skills.md)

- 근거: [skills/optimize-for-gpu/SKILL.md · Choose the Smallest Suitable Layer / 3. Try the least disruptive implementation](https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/optimize-for-gpu/SKILL.md), [skills/optimize-for-gpu/references/decision_framework.md · (라이브러리별 판단)](https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/optimize-for-gpu/references/decision_framework.md)
- 학습에 쓰는 법: 학습 파이프라인 가속은 프레임워크 내부 최적화(호스트 왕복 제거·컴파일·배치)부터, 커스텀 커널은 마지막
- 함정: 고정 행 수 임계값을 적합성 증거로 쓰지 말고 실제 모양·장비로 측정하라고 명시

```
Do not move code out of PyTorch, JAX, TensorFlow, or another GPU-native framework merely to use
one of these libraries. First remove CPU round trips and use the framework's compiler, profiler,
mixed-precision, and batching facilities.
```

