# Use Python generator yield as communication points to interleave compute and communication across batches (`generator-async-comm-overlap`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `host-sync`
- Repositories: 1

Also known as: Use Python generator yields as communication points to interleave compute and communication across several batches

## Cases

### [microsoft/dion](../../analyses/microsoft__dion.md)

- Evidence: [dion/opt_utils.py · AsyncRuntime](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/opt_utils.py), [dion/opt_utils.py · AsyncTask](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/opt_utils.py)
- Use in training: Inside an optimizer step, run batch i+1's Newton-Schulz while batch i waits on all_to_all to hide communication.
- Pitfalls: Runs max_concurrent_tasks at a time - too many raises buffer memory

