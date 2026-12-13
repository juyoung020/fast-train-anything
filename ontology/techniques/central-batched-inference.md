# Run all actors' observations through fixed inference_batch_size batches on the learner TPU/GPU (fixed tf.function input_signature) (`central-batched-inference`)

- Category: `scheduling-batching`
- Bottleneck: `communication`, `gpu-idle`, `launch-overhead`, `recompilation`
- Repositories: 2

Also known as: Gather actor inference requests and run them on device in batch_size units, pad after timeout if short to keep fixed shapes / Infer all actors' observations on the learner TPU/GPU in fixed inference_batch_size batches (fixed tf.function input_signature)

## Cases

### [google-deepmind/acme](../../analyses/google-deepmind__acme.md)

- Evidence: [acme/jax/inference_server.py · InferenceServer, InferenceServerConfig(batch_size, update_period, timeout)](https://github.com/google-deepmind/acme/blob/59d9a6769d9b082c636186e14fa27a557eca0703/acme/jax/inference_server.py)
- Use in training: Many CPU envs + GPU policy: central batching instead of per-actor small-batch inference

### [google-research/seed_rl](../../analyses/google-research__seed_rl.md)

- Evidence: [agents/vtrace/learner.py · inference (tf.function input_signature, inference_batch_size), UnrollStore, Aggregator](https://github.com/google-research/seed_rl/blob/0e1e0ac9178a670ad1e1463baed92020e88905ec/agents/vtrace/learner.py)
- Effect: claim: 40% to 80% cost reduction; millions of frames per second; source: https://arxiv.org/abs/1910.06591; conditions: paper experiments
- Use in training: CPU envs + single accelerator learner architecture

