# Encode template images once into an object model, then run only the decoder per query (`encode-once-decode-many`)

- Category: `model-reduction`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Encode template images once to build the object model; afterwards run only the decoder per query

## Cases

### [DLR-RM/NeMO](../../analyses/DLR-RM__NeMO.md)

- Evidence: [src/nemolib/model.py · encode_images / decode_images / _generate_neural_object_model (torch.no_grad)](https://github.com/DLR-RM/NeMO/blob/76478815baf2c99002cccbee98426773fa4e59cd/src/nemolib/model.py)
- Use in training: Embed fixed conditions (map, object, goal) once and cache; run only a light decoder each step.

