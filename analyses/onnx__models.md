# onnx/models (relevance: none)
A zoo of pretrained ONNX models. Support ended and it moved to Hugging Face `onnxmodelzoo`. No training or simulation code.
Worth taking: compare backends with the per-model `test_data_set_*` input/expected output (export verification), the device, version and operation-count records of TurnkeyML `turnkey_stats.yaml`, and the Intel Neural Compressor INT8 quantization guide based on an accuracy criterion.
Use in training: after exporting a policy to ONNX, compare on a fixed input, and judge deployment INT8 by a win-rate lower bound.
Source: https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/README.md
