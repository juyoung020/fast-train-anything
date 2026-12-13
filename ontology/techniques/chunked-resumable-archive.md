# Store bulk rollout results compressed per chunk, checksum manifest for resume and recovery (`chunked-resumable-archive`)

- Category: `data-pipeline`
- Bottleneck: `correctness-risk`, `serialization`
- Repositories: 1

Also known as: Store bulk rollout results as compressed chunks, resume/recover via a checksum manifest

## Cases

### [GH-X-ST/Nausicaa](../../analyses/GH-X-ST__Nausicaa.md)

- Evidence: [03_Control/03_Primitives/dense_archive_chunking.py · chunk status and repair helpers](https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/03_Primitives/dense_archive_chunking.py), [03_Control/03_Primitives/dense_archive_runtime.py · chunked, resumable, compressed, worker-enabled, checksum-manifested](https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/03_Primitives/dense_archive_runtime.py)
- Use in training: When building offline datasets or eval archives takes hours, resume from the stop point via per-chunk completion marks and hashes.
- Pitfalls: chunk hash (file_sha256) detects corruption and partial writes

