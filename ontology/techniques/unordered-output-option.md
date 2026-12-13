# in_order=False emits finished results immediately so slow tail samples do not block later ones; True restores order via a sorting thread with a prebuffer (`unordered-output-option`)

- Category: `scheduling-batching`
- Bottleneck: `straggler`, `tail-latency`
- Repositories: 1

Also known as: With in_order=False emit finished results immediately so slow samples (the tail) do not block later ones; with True a sorting thread restores order through a pre-buffer

## Cases

### [meta-pytorch/data](../../analyses/meta-pytorch__data.md)

- Evidence: [torchdata/nodes/map.py · _sort_worker](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/map.py)
- Use in training: In async actors, process env results in the order they finish (removes tail latency)
- Pitfalls: Order-agnostic mode breaks reproducibility (resume does not give exactly the same order)

```
if idx == cur_idx:
    out_q.put((item, cur_idx), block=False); cur_idx += 1
else:
    buffer[idx] = item
while cur_idx in buffer:
    out_q.put((buffer.pop(cur_idx), cur_idx), block=False); cur_idx += 1
```

