# Link CPU launches and GPU execution via correlation id and external correlation to attribute GPU time per operator (`cpu-gpu-correlation-linking`)

- Category: `diagnose`
- Bottleneck: `launch-overhead`
- Repositories: 1

Also known as: Attribute GPU time per operator by linking CPU launches and GPU execution via correlation id and external correlation

## Cases

### [pytorch/kineto](../../analyses/pytorch__kineto.md)

- Evidence: [libkineto/src/GenericActivityProfiler.cpp · clientActivityTraceMap_, streamSpanMap_, correlatedCudaActivities_](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/GenericActivityProfiler.cpp), [libkineto/src/CuptiActivityApi.cpp · pushCorrelationID (CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION)](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/CuptiActivityApi.cpp)
- Use in training: Wrapping with a module name (record_function) lets you read 'how many ms the reward computation takes on the GPU' directly
- Pitfalls: GPU event timestamps sometimes arrive broken, so GPU starts earlier than the CPU launch are filtered out
- Pitfalls: Events outside the capture window (out_of_range) are dropped

