import argparse
import json
from pathlib import Path

import numpy as np

from config_utils import load_config_with_base, resolve_path


def require_module(name):
    try:
        return __import__(name)
    except ImportError as exc:
        raise ImportError(
            f"Missing required dependency '{name}'. Install the host export stack before running this command."
        ) from exc


def checkpoint_model_config(checkpoint_cfg, export_cfg):
    model_cfg = checkpoint_cfg.get("model", export_cfg.get("model"))
    if model_cfg is not None:
        return model_cfg
    return {
        "name": "square_seg",
        "params": {
            "channels": checkpoint_cfg.get("channels", export_cfg.get("channels", 32)),
            "layers": checkpoint_cfg.get("layers", export_cfg.get("layers", 13)),
            "kernel_size": checkpoint_cfg.get("kernel_size", export_cfg.get("kernel_size", 3)),
        },
    }


def max_abs_diff(a, b):
    return float(np.max(np.abs(a - b)))


def sigmoid(x):
    x = np.clip(x, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-x))


def mask_dice_from_logits(logits, masks, threshold):
    predictions = (sigmoid(logits) > threshold).astype(np.float32)
    masks = (masks > 0.5).astype(np.float32)
    intersection = float((predictions * masks).sum())
    prediction_sum = float(predictions.sum())
    mask_sum = float(masks.sum())
    return (2.0 * intersection + 1.0) / (prediction_sum + mask_sum + 1.0)


def representative_dataset(image_paths, image_height, image_width, load_image_array):
    def generator():
        for image_path in image_paths:
            image = load_image_array(image_path, image_height=image_height, image_width=image_width)
            yield [image.reshape(1, image_height, image_width, 1).astype(np.float32)]

    return generator


def build_concrete_export_function(tf_module, keras_model, image_height, image_width):
    @tf_module.function(
        input_signature=[
            tf_module.TensorSpec(
                [1, image_height, image_width, 1],
                tf_module.float32,
                name="input",
            )
        ]
    )
    def serve(x):
        return keras_model(x, training=False)

    return serve.get_concrete_function()


def quantize_input(array, details):
    dtype = np.dtype(details["dtype"])
    scale, zero_point = details.get("quantization", (0.0, 0))
    nhwc = np.transpose(array, (0, 2, 3, 1)).astype(np.float32)
    if np.issubdtype(dtype, np.floating) or not scale:
        return nhwc.astype(dtype)
    quantized = np.round(nhwc / scale + zero_point)
    return np.clip(quantized, np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)


def dequantize_output(array, details):
    scale, zero_point = details.get("quantization", (0.0, 0))
    if not scale:
        return array.astype(np.float32)
    return (array.astype(np.float32) - zero_point) * scale


def run_tflite_logits(interpreter, nchw_input):
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    interpreter.set_tensor(input_details["index"], quantize_input(nchw_input, input_details))
    interpreter.invoke()
    output = interpreter.get_tensor(output_details["index"])
    output = dequantize_output(output, output_details)
    return np.transpose(output, (0, 3, 1, 2))


def export_numpy_weights(torch_model, torch_module, output_path):
    conv_layers = [module for module in torch_model.modules() if isinstance(module, torch_module.nn.Conv2d)]
    payload = {
        "layer_count": np.array([len(conv_layers)], dtype=np.int32),
    }
    for index, layer in enumerate(conv_layers):
        payload[f"conv_{index:02d}_weight"] = layer.weight.detach().cpu().numpy().transpose(2, 3, 1, 0).astype(np.float32)
        payload[f"conv_{index:02d}_bias"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(output_path, **payload)
    return len(conv_layers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/export.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    torch = require_module("torch")
    tf = require_module("tensorflow")
    from dataset import find_image_files, load_image_array
    from keras_mirror import build_keras_model, copy_conv_weights_from_torch, run_keras_logits
    from model import build_model

    config_path, _, cfg = load_config_with_base(args.config, "export")
    artifacts_dir = resolve_path(config_path, cfg["artifacts_dir"])
    checkpoint_path = resolve_path(config_path, args.checkpoint or cfg.get("checkpoint", "../artifacts/model.pt"))
    output_path = resolve_path(config_path, args.output or cfg.get("output", "../artifacts/model.tflite"))
    report_path = resolve_path(config_path, cfg.get("report", "../artifacts/export_report.json"))
    cpu_output_path = resolve_path(config_path, cfg.get("cpu_output", "../artifacts/model_cpu.tflite"))
    cpu_weights_path = resolve_path(config_path, cfg.get("cpu_weights_output", "../artifacts/model_cpu_weights.npz"))
    rep_dir = resolve_path(config_path, cfg.get("representative_dataset_dir", cfg.get("train_dir")))
    rep_glob = cfg.get("representative_glob", "*_image.tif")
    rep_count = cfg.get("representative_count", cfg.get("calibration_frames", 128))
    image_height = cfg["image_height"]
    image_width = icfg["image_width"]
    tolerance = float(cfg.get("parity_tolerance", 1e-4))
    tflite_tolerance = float(cfg.get("tflite_tolerance", 0.15))
    mask_threshold = float(cfg.get("mask_threshold", 0.5))
    sample_mask_threshold = float(cfg.get("sample_mask_dice_threshold", 0.98))
    input_type_name = cfg.get("input_type", "uint8").lower()
    output_type_name = cfg.get("output_type", "int8").lower()

    if (
        artifacts_dir is None
        or checkpoint_path is None
        or output_path is None
        or report_path is None
        or rep_dir is None
        or cpu_weights_path is None
        or cpu_output_path is None
    ):
        raise ValueError("One or more export paths failed to resolve")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_weights_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = checkpoint_model_config(checkpoint.get("config", {}), cfg)

    torch_model = build_model(model_cfg)
    torch_model.load_state_dict(checkpoint["model_state"])
    torch_model.eval()
    exported_layers = export_numpy_weights(torch_model, torch, cpu_weights_path)

    rep_images = find_image_files(rep_dir, pattern=rep_glob)[:rep_count]
    sample_image_path = resolve_path(config_path, cfg.get("sample_image")) or rep_images[0]
    sample_mask_path = sample_image_path.with_name(sample_image_path.name.replace("_image.tif", "_label.tif"))
    if not sample_mask_path.exists():
        sample_image_path = rep_images[0]
        sample_mask_path = sample_image_path.with_name(sample_image_path.name.replace("_image.tif", "_label.tif"))

    dummy_nchw = np.random.default_rng(0).random((1, 1, image_height, image_width), dtype=np.float32)
    sample_nchw = load_image_array(
        sample_image_path,
        image_height=image_height,
        image_width=image_width,
    ).reshape(1, 1, image_height, image_width)
    sample_mask = load_image_array(
        sample_mask_path,
        image_height=image_height,
        image_width=image_width,
    ).reshape(1, 1, image_height, image_width)

    with torch.no_grad():
        torch_dummy = torch_model(torch.from_numpy(dummy_nchw)).numpy()
        torch_sample = torch_model(torch.from_numpy(sample_nchw)).numpy()

    keras_model = build_keras_model(
        model_cfg,
        image_height=image_height,
        image_width=image_width,
        batch_size=1,
    )
    copy_conv_weights_from_torch(torch_model, keras_model)
    keras_dummy = run_keras_logits(keras_model, dummy_nchw)
    keras_sample = run_keras_logits(keras_model, sample_nchw)

    dummy_diff = max_abs_diff(torch_dummy, keras_dummy)
    sample_diff = max_abs_diff(torch_sample, keras_sample)
    if dummy_diff > tolerance or sample_diff > tolerance:
        raise RuntimeError(
            f"PyTorch and Keras mirror diverged beyond tolerance {tolerance}: "
            f"dummy={dummy_diff}, sample={sample_diff}"
        )

    concrete_fn = build_concrete_export_function(tf, keras_model, image_height, image_width)

    cpu_converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn])
    cpu_tflite_model = cpu_converter.convert()
    cpu_output_path.write_bytes(cpu_tflite_model)

    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset(rep_images, image_height, image_width, load_image_array)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8 if input_type_name == "uint8" else tf.int8
    converter.inference_output_type = tf.uint8 if output_type_name == "uint8" else tf.int8

    tflite_model = converter.convert()
    output_path.write_bytes(tflite_model)

    interpreter = tf.lite.Interpreter(model_path=str(output_path))
    interpreter.allocate_tensors()
    tflite_dummy = run_tflite_logits(interpreter, dummy_nchw)
    tflite_sample = run_tflite_logits(interpreter, sample_nchw)
    tflite_dummy_diff = max_abs_diff(torch_dummy, tflite_dummy)
    tflite_sample_diff = max_abs_diff(torch_sample, tflite_sample)
    sample_mask_dice = mask_dice_from_logits(tflite_sample, sample_mask, mask_threshold)
    if (tflite_dummy_diff > tflite_tolerance or tflite_sample_diff > tflite_tolerance) and sample_mask_dice < sample_mask_threshold:
        raise RuntimeError(
            f"TFLite parity exceeded tolerance {tflite_tolerance} and sample mask dice {sample_mask_dice} "
            f"fell below threshold {sample_mask_threshold}: dummy={tflite_dummy_diff}, sample={tflite_sample_diff}"
        )

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    report = {
        "checkpoint": str(checkpoint_path),
        "model": str(output_path),
        "cpu_model": str(cpu_output_path),
        "cpu_weights": str(cpu_weights_path),
        "exported_conv_layers": exported_layers,
        "sample_image": str(sample_image_path),
        "representative_dataset_dir": str(rep_dir),
        "representative_count": len(rep_images),
        "model_config": model_cfg,
        "parity_tolerance": tolerance,
        "tflite_tolerance": tflite_tolerance,
        "mask_threshold": mask_threshold,
        "sample_mask_dice_threshold": sample_mask_threshold,
        "sample_mask_dice": sample_mask_dice,
        "torch_vs_keras_max_abs_diff": {
            "dummy": dummy_diff,
            "sample": sample_diff,
        },
        "torch_vs_tflite_max_abs_diff": {
            "dummy": tflite_dummy_diff,
            "sample": tflite_sample_diff,
        },
        "input_details": {
            "shape": input_details["shape"].tolist(),
            "dtype": str(input_details["dtype"]),
            "quantization": list(input_details.get("quantization", (0.0, 0))),
        },
        "output_details": {
            "shape": output_details["shape"].tolist(),
            "dtype": str(output_details["dtype"]),
            "quantization": list(output_details.get("quantization", (0.0, 0))),
        },
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
