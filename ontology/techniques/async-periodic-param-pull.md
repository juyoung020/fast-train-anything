# Request parameters asynchronously via ThreadPoolExecutor(1) every update_period steps/time and swap on arrival (actors never wait) (`async-periodic-param-pull`)

- Category: `thread-sync-reduction`
- Bottleneck: `communication`, `host-sync`
- Repositories: 1

Also known as: Request params asynchronously via ThreadPoolExecutor(1) every update_period steps/time, swap on arrival (actors never wait)

## Cases

### [google-deepmind/acme](../../analyses/google-deepmind__acme.md)

- Evidence: [acme/jax/variable_utils.py · VariableClient.update(wait=False), _async_request](https://github.com/google-deepmind/acme/blob/59d9a6769d9b082c636186e14fa27a557eca0703/acme/jax/variable_utils.py)
- Use in training: Actor policy updates do not stall rollouts

