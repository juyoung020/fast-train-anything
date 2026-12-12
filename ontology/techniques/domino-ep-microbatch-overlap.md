# 한 MoE 층 호출에 같은 모양 마이크로배치 여럿을 넣고 단계별로 번갈아 돌려 (`domino-ep-microbatch-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`, `gpu-idle`
- 사용 저장소: 1개

다른 이름: 한 MoE 층 호출에 같은 모양 마이크로배치 여럿을 넣고 단계별로 번갈아 돌려(attn·gate→pre-dispatch→dispatch→expert→combine) 한 배치의 EP dispatch/combine 통신을 다른 배치의 전문가 계산 뒤에 숨김

## 사례

### [InternLM/xtuner](../../analyses/InternLM__xtuner.md)

- 근거: [xtuner/v1/module/decoder_layer/moe_decoder_layer.py · MoEDecoderLayer._micro_batch_forward](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/decoder_layer/moe_decoder_layer.py), [xtuner/v1/module/dispatcher/deepep.py · DeepEP dispatch/combine (EventOverlap, async_finish)](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/dispatcher/deepep.py)
- 학습에 쓰는 법: EP 통신 비중이 큰 MoE 학습에서 GPU 유휴를 없앤다(DeepSeek DualPipe 의 층 안 축소판)
- 함정: 마이크로배치끼리 모양이 같아야 컴파일된 동적 토큰 계약이 유지됨
- 함정: 순방향 이벤트(forward_previous_event)와 역방향 완료 이벤트를 짝으로 넘겨야 역전파에서도 겹침이 유지됨 — 하나만 주면 내부 오류로 막음
- 함정: 마이크로배치 수만큼 활성 메모리가 동시에 살아 있음

```
Passing lists runs several equal-shaped micro-batches in one layer invocation (domino EP),
so that the expert dispatch/combine communication of one micro-batch overlaps the expert
compute of another.
...
dispatched = self.dispatcher.dispatch(pre_dispatched=pre_dispatched, topk_weights=..., async_op=True)
```

