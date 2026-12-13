# Separate per-host logical input feeds from the global physical batch (InputDispatcher): only some hosts read data, others pad, shapes converted (`logical-physical-batch-dispatch`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `preprocessing-cost`
- Repositories: 1

Also known as: Separate per-host logical input feeds from the global physical batch (InputDispatcher) so only some hosts read data and the rest pad, converting only shapes

## Cases

### [apple/axlearn](../../analyses/apple__axlearn.md)

- Evidence: [axlearn/common/input_dispatch.py · BaseInputDispatcher (num_logical_feeds, logical_to_physical_batch)](https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/input_dispatch.py)
- Use in training: Avoid every host preprocessing when hosts outnumber the batch.

