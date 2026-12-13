# Container-Python ZMQ REQ/REP over IPC sockets with deferred-reply correlation (`zmq-ipc-req-rep-bridge`)

- Category: `data-pipeline`
- Bottleneck: `communication`, `serialization`
- Repositories: 1

Also known as: Container-Python ZMQ REQ/REP over IPC sockets with late-reply correlation handling

## Cases

### [JacopoPan/aerial-autonomy-stack](../../analyses/JacopoPan__aerial-autonomy-stack.md)

- Evidence: [aas-gym/src/aas_gym/aas_env.py · AASEnv.reset](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/aas-gym/src/aas_gym/aas_env.py)
- Use in training: For step-synchronous communication with external simulator processes, use IPC sockets and request-reply correlation instead of TCP to cut overhead and ghost replies.
- Pitfalls: timeout retries 3 times, extended to 300 s only for reset

```
self.socket.setsockopt(zmq.REQ_RELAXED, 1)
self.socket.setsockopt(zmq.REQ_CORRELATE, 1)
self.socket.connect(f"ipc://{ipc_file}")
```

