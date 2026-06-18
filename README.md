# Coral Dev Board Mini Model Example

Generic host-side tooling for exporting quantized TFLite models and compiling them for the Coral Dev Board Mini Edge TPU, plus one working square-segmentation example model.

The full report for this example is available at [docs/coral_report.pdf](docs/coral_report.pdf).

The generic part of this repository is the Coral/TFLite/Edge TPU flow:

- `configs/compile_edgetpu_template.yaml`: starting point for compiling another TFLite model.
- `scripts/coral_export_compile.sh`: one-command wrapper that exports TFLite on the host and then runs the Edge TPU compiler.
- `tools/compile_edgetpu.py`: YAML-driven Edge TPU compile helper.

The model-specific part lives under `models/`:

- `models/square_seg_32x13/`: final square segmentation example.

## Runtime Target

This flow targets the Coral Dev Board Mini runtime described in the official Coral getting-started guide:

https://coral.ai/docs/dev-board-mini/get-started/

The board-side example uses TensorFlow Lite CPU inference and TensorFlow Lite with the Edge TPU delegate.

## Host Setup

Create the host virtual environment and install the validated package set from `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

This repository was validated with the versions pinned in `requirements.txt`, including `torch 2.12.0+cpu`, `tensorflow-cpu 2.21.0`, and `mendel-development-tool 1.5.2`.

Use the bundled Edge TPU compiler shipped under `tools/edgetpu-compiler/` and verify that exact binary:

```bash
./tools/edgetpu-compiler/usr/bin/edgetpu_compiler --version
```

The compile preset already points at that local compiler path. If you need to refresh the bundled compiler, follow:

https://coral.ai/docs/edgetpu/compiler/

## Compile the Included Example

The square segmentation example is organized under `models/square_seg_32x13/`. To train it:

```bash
cd models/square_seg_32x13
python3 src/train.py --config configs/train.yaml
```

To export quantized TFLite and then compile it for the Edge TPU with one command from the repository root:

```bash
./scripts/coral_export_compile.sh models/square_seg_32x13/configs/compile.yaml
```

This wrapper infers the sibling `export.yaml`, runs the host-side PyTorch-to-Keras-to-TFLite export first, and then launches the Edge TPU compiler. The compile YAML still selects the exported TFLite path, the compiler output folder, and the compiler flags.

## Run on the Board

For the included example, copy `models/square_seg_32x13/` to the board and run from that folder:

```bash
python3 src/run_tflite.py --config configs/run_cpu_board.yaml
python3 src/run_tflite.py --config configs/run_edgetpu.yaml
```

The inference script is YAML-driven and only takes `--config`. Before running it, edit the chosen YAML to point `image:` at the TIFF image you want to test.
