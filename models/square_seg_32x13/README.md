# Square Segmentation 32x13 Example

This folder is one concrete model example for the generic Coral Dev Board Mini TFLite and Edge TPU flow.

Model summary:

- Input: `1x128x128x1` grayscale image for TFLite, derived from TIFF pixels scaled to `[0, 1]` before quantization.
- Output: `1x128x128x1` logits.
- PyTorch training graph: `Conv2d`, `ReLU`.
- Keras/TFLite inference graph: `Conv2D`, `ReLU`.
- Edge TPU compile target: INT8 quantized TFLite.

Produced artifacts:

- `artifacts/model.pt`: PyTorch checkpoint from training.
- `artifacts/model.tflite`: quantized TFLite model from the Keras mirror export.
- `artifacts/model_edgetpu.tflite`: Edge TPU-compiled model.
- `artifacts/export_report.json`: export parity and quantization report.
- `artifacts/compile_report.json`: Edge TPU compiler summary.

## Train the Example Model

From this folder:

```bash
python3 src/train.py --config configs/train.yaml
```

Edit `model.name` and `model.params` inside `configs/train.yaml` to change which model the example trains. If you add another architecture, add its builders in both `src/model.py` and `src/keras_mirror.py`.

## Export and Compile in One Command

From the repository root:

```bash
./scripts/coral_export_compile.sh models/square_seg_32x13/configs/compile.yaml
```

This wrapper infers `models/square_seg_32x13/configs/export.yaml`, exports `artifacts/model.tflite` on the host, and then launches the Edge TPU compiler.

## Manual Re-export Quantized TFLite

From this folder:

```bash
python3 src/export_tflite.py --config configs/export.yaml
```

## Manual Recompile Edge TPU Artifacts

From the repository root:

```bash
python3 tools/compile_edgetpu.py --config models/square_seg_32x13/configs/compile.yaml
```

## Run CPU Inference on the Board

From this folder on the board:

```bash
python3 src/run_tflite.py --config configs/run_cpu_board.yaml
```

## Run Edge TPU Inference on the Board

From this folder on the board:

```bash
python3 src/run_tflite.py --config configs/run_edgetpu.yaml
```

Before running either preset, update the `image:` field in the selected YAML if you want to test a different TIFF input.
