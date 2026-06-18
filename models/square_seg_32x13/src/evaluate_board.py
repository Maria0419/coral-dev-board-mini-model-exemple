import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from config_utils import load_config_with_base, resolve_path
from run_tflite import (
    build_interpreter,
    load_numpy_cpu_weights,
    preprocess_image,
    run_numpy_cpu_layers,
    run_tflite_inference,
    save_mask,
    sigmoid,
)


def collect_image_paths(root, pattern, limit=None):
    images = sorted(Path(root).rglob(pattern))
    if limit is not None:
        images = images[: limit]

    return images


def load_label(path, height, width):
    image = Image.open(path).convert("L")
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.NEAREST)
    return (np.asarray(image, dtype=np.uint8) > 127).astype(np.float32)


def compute_metrics(mask, label):
    prediction = (mask > 127).astype(np.float32)
    intersection = float((prediction * label).sum())
    prediction_sum = float(prediction.sum())
    label_sum = float(label.sum())
    union = prediction_sum + label_sum - intersection
    dice = (2.0 * intersection + 1.0) / (prediction_sum + label_sum + 1.0)
    iou = (intersection + 1.0) / (union + 1.0)
    return dice, iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_cpu_board.yaml")
    args = parser.parse_args()

    config_path, _, cfg = load_config_with_base(args.config, "run")
    runtime = str(cfg.get("runtime", "cpu"))

    image_height = cfg.get("image_height", 128)
    image_width = cfg.get("image_width", 128)
    threshold = cfg.get("threshold", 0.5)

    samples_root = resolve_path(config_path, cfg.get("samples_dir", "../eval_samples"))
    output_dir = resolve_path(config_path, cfg.get("output_dir", "../artifacts/eval"))
    report_path = resolve_path(config_path, cfg.get("report", "../artifacts/eval_report.json"))

    pattern = cfg.get("image_glob", "*_image.tif")
    limit = cfg.get("limit")
    save_limit = cfg.get("save_limit", 2)


    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    image_paths = collect_image_paths(samples_root, pattern, limit=limit)
    delegate_options = cfg.get("delegate_options", {}) or {}

    backend_name = None
    delegate_library = None
    input_details = None
    output_details = None
    layers = None
    interpreter = None

    if runtime == "cpu" and str(cfg.get("cpu_backend", "numpy")) == "numpy":
        weights_path = resolve_path(config_path, cfg.get("weights", "../artifacts/model_cpu_weights.npz"))

        layers = load_numpy_cpu_weights(weights_path)
        backend_name = "numpy"
        model_ref = str(weights_path)
    else:
        model_path = resolve_path(config_path, cfg.get("tflite", "../artifacts/model_edgetpu.tflite"))

        runtime_cfg = {
            "runtime": runtime,
            "model_path": model_path,
            "delegate_library": cfg.get("delegate_library", "libedgetpu.so.1"),
            "delegate_options": delegate_options,
        }
        interpreter, backend_name, delegate_library = build_interpreter(runtime_cfg)
        input_details = interpreter.get_input_details()[0]
        output_details = interpreter.get_output_details()[0]
        model_ref = str(model_path)

    rows = []
    total_preprocess = 0.0
    total_inference = 0.0
    total_postprocess = 0.0
    total_dice = 0.0
    total_iou = 0.0

    for index, image_path in enumerate(image_paths):
        label_path = image_path.with_name(image_path.name.replace('_image.tif', '_label.tif'))
        preprocess_start = time.perf_counter()
        input_tensor = preprocess_image(image_path, image_height, image_width)
        label = load_label(label_path, image_height, image_width)
        preprocess_ms = (time.perf_counter() - preprocess_start) * 1000.0

        inference_start = time.perf_counter()
        if layers is not None:
            logits = run_numpy_cpu_layers(input_tensor, layers)
        else:
            logits, _, _ = run_tflite_inference(interpreter, input_tensor)
        inference_ms = (time.perf_counter() - inference_start) * 1000.0

        post_start = time.perf_counter()
        probs = sigmoid(logits[0, :, :, 0])
        mask = (probs > threshold).astype(np.uint8) * 255
        dice, iou = compute_metrics(mask, label)
        postprocess_ms = (time.perf_counter() - post_start) * 1000.0

        if index < save_limit:
            save_mask(mask, output_dir / f'sample_{index:02d}_{runtime}.png')
            Image.fromarray((label * 255).astype(np.uint8)).save(output_dir / f'sample_{index:02d}_label.png')
            Image.fromarray((input_tensor[0, :, :, 0] * 255).astype(np.uint8)).save(output_dir / f'sample_{index:02d}_input.png')

        row = {
            'image': str(image_path.name),
            'label': str(label_path.name),
            'dice': dice,
            'iou': iou,
            'timing_ms': {
                'preprocess': preprocess_ms,
                'inference': inference_ms,
                'postprocess': postprocess_ms,
                'total': preprocess_ms + inference_ms + postprocess_ms,
            },
        }
        rows.append(row)
        total_preprocess += preprocess_ms
        total_inference += inference_ms
        total_postprocess += postprocess_ms
        total_dice += dice
        total_iou += iou

    report = {
        'runtime': runtime,
        'backend': backend_name,
        'delegate_library': delegate_library,
        'model': model_ref,
        'threshold': threshold,
        'sample_count': len(rows),
        'mean_dice': total_dice / len(rows),
        'mean_iou': total_iou / len(rows),
        'timing_ms': {
            'preprocess_mean': total_preprocess / len(rows),
            'inference_mean': total_inference / len(rows),
            'postprocess_mean': total_postprocess / len(rows),
            'total_mean': (total_preprocess + total_inference + total_postprocess) / len(rows),
            'total_sum': total_preprocess + total_inference + total_postprocess,
        },
        'saved_examples': save_limit,
        'input_details': {
            'shape': [1, image_height, image_width, 1],
            'dtype': 'float32' if layers is not None else str(input_details['dtype']),
        },
        'output_details': {
            'shape': [1, image_height, image_width, 1],
            'dtype': 'float32' if layers is not None else str(output_details['dtype']),
        },
        'results': rows,
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
