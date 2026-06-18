import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from config_utils import load_config_with_base, resolve_path


def load_tflite_backend():
    try:
        from tflite_runtime.interpreter import Interpreter, load_delegate

        return {
            "backend": "tflite_runtime",
            "Interpreter": Interpreter,
            "load_delegate": load_delegate,
        }
    except ImportError:
        import tensorflow as tf

        return {
            "backend": "tensorflow",
            "Interpreter": tf.lite.Interpreter,
            "load_delegate": tf.lite.experimental.load_delegate,
        }


def preprocess_image(path, height, width):
    image = Image.open(path).convert("L")
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array.reshape(1, height, width, 1)


def quantize_input(array, details):
    dtype = np.dtype(details["dtype"])
    scale, zero_point = details.get("quantization", (0.0, 0))
    if np.issubdtype(dtype, np.floating) or not scale:
        return array.astype(dtype)
    quantized = np.round(array / scale + zero_point)
    return np.clip(quantized, np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)


def dequantize_output(array, details):
    scale, zero_point = details.get("quantization", (0.0, 0))
    if not scale:
        return array.astype(np.float32)
    return (array.astype(np.float32) - zero_point) * scale


def sigmoid(x):
    x = np.clip(x, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-x))


def build_interpreter(cfg):
    backend = load_tflite_backend()
    delegates = []
    delegate_library = None

    if cfg["runtime"] == "edgetpu":
        delegate_library = cfg.get("delegate_library", "libedgetpu.so.1")
        delegates.append(backend["load_delegate"](delegate_library, options=cfg.get("delegate_options", {})))

    interpreter = backend["Interpreter"](
        model_path=str(cfg["model_path"]),
        experimental_delegates=delegates or None,
    )
    interpreter.allocate_tensors()
    return interpreter, backend["backend"], delegate_library


def _same_conv_hwc(x, kernel, bias, kernel_cols=None):
    kh, kw, channels, out_channels = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2
    x_padded = np.pad(x, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="constant")
    height, width, _ = x.shape
    windows = np.lib.stride_tricks.as_strided(
        x_padded,
        shape=(height, width, kh, kw, channels),
        strides=(
            x_padded.strides[0],
            x_padded.strides[1],
            x_padded.strides[0],
            x_padded.strides[1],
            x_padded.strides[2],
        ),
        writeable=False,
    )
    cols = np.ascontiguousarray(windows.reshape(height * width, kh * kw * channels))
    if kernel_cols is None:
        kernel_cols = np.ascontiguousarray(kernel.reshape(kh * kw * channels, out_channels))
    output = np.dot(cols, kernel_cols).reshape(height, width, out_channels)
    output += bias.reshape(1, 1, out_channels)
    return output.astype(np.float32, copy=False)


def load_numpy_cpu_weights(path):
    data = np.load(path)
    layer_count = data["layer_count"][0]
    layers = []
    for index in range(layer_count):
        kernel = data[f"conv_{index:02d}_weight"]
        bias = data[f"conv_{index:02d}_bias"]
        kernel_cols = np.ascontiguousarray(kernel.reshape(-1, kernel.shape[-1]))
        layers.append((kernel, bias, kernel_cols))
    return layers


def run_numpy_cpu_layers(input_tensor, layers):
    x = input_tensor[0].astype(np.float32)
    for index, (kernel, bias, kernel_cols) in enumerate(layers):
        x = _same_conv_hwc(x, kernel, bias, kernel_cols)
        if index + 1 < len(layers):
            np.maximum(x, 0.0, out=x)
    return x.reshape(1, x.shape[0], x.shape[1], x.shape[2])


def run_numpy_cpu(input_tensor, weights_path):
    layers = load_numpy_cpu_weights(weights_path)
    return run_numpy_cpu_layers(input_tensor, layers), layers


def run_tflite_inference(interpreter, input_tensor):
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    invoke_input = quantize_input(input_tensor, input_details)
    interpreter.set_tensor(input_details["index"], invoke_input)
    interpreter.invoke()
    logits = interpreter.get_tensor(output_details["index"])
    logits = dequantize_output(logits, output_details)
    return logits, input_details, output_details


def save_mask(mask, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/run_cpu_board.yaml")
    args = parser.parse_args()

    config_path, _, cfg = load_config_with_base(args.config, "run")
    image_path = resolve_path(config_path, cfg.get("image"))
    output_path = resolve_path(config_path, cfg.get("output", "../artifacts/mask.png"))

    runtime = cfg.get("runtime", "cpu")
    image_height = cfg.get("image_height", cfg.get("height", 128))
    image_width = cfg.get("image_width", cfg.get("width", 128))
    threshold = cfg.get("threshold", 0.5)
    delegate_options = cfg.get("delegate_options", {}) or {}


    preprocess_start = time.perf_counter()
    input_tensor = preprocess_image(image_path, image_height, image_width)
    preprocess_ms = (time.perf_counter() - preprocess_start) * 1000.0

    if runtime == "cpu" and str(cfg.get("cpu_backend", "numpy")) == "numpy":
        weights_path = resolve_path(config_path, cfg.get("weights", "../artifacts/model_cpu_weights.npz"))
        if weights_path is None:
            raise ValueError("weights must resolve to a real path for cpu_backend=numpy")
        layers = load_numpy_cpu_weights(weights_path)
        inference_start = time.perf_counter()
        logits = run_numpy_cpu_layers(input_tensor, layers)
        inference_ms = (time.perf_counter() - inference_start) * 1000.0
        post_start = time.perf_counter()
        probs = sigmoid(logits[0, :, :, 0])
        mask = (probs > threshold).astype(np.uint8) * 255
        save_mask(mask, output_path)
        postprocess_ms = (time.perf_counter() - post_start) * 1000.0
        report = {
            "runtime": runtime,
            "backend": "numpy",
            "delegate_library": None,
            "model": str(weights_path),
            "image": str(image_path),
            "output": str(output_path),
            "threshold": threshold,
            "mask_shape": list(mask.shape),
            "input_details": {
                "shape": list(input_tensor.shape),
                "dtype": str(input_tensor.dtype),
                "quantization": [0.0, 0],
            },
            "output_details": {
                "shape": list(logits.shape),
                "dtype": str(logits.dtype),
                "quantization": [0.0, 0],
            },
            "layer_count": len(layers),
            "timing_ms": {
                "preprocess": preprocess_ms,
                "inference": inference_ms,
                "postprocess": postprocess_ms,
                "total": preprocess_ms + inference_ms + postprocess_ms,
            },
        }
        print(json.dumps(report, indent=2))
        return

    model_path = resolve_path(config_path, cfg.get("tflite", "../artifacts/model.tflite"))
    if model_path is None:
        raise ValueError("tflite must resolve to a real path for tflite runtimes")

    runtime_cfg = {
        "runtime": runtime,
        "model_path": model_path,
        "delegate_library": cfg.get("delegate_library", "libedgetpu.so.1"),
        "delegate_options": delegate_options,
    }

    interpreter, backend_name, delegate_library = build_interpreter(runtime_cfg)
    inference_start = time.perf_counter()
    logits, input_details, output_details = run_tflite_inference(interpreter, input_tensor)
    inference_ms = (time.perf_counter() - inference_start) * 1000.0

    post_start = time.perf_counter()
    probs = sigmoid(logits[0, :, :, 0])
    mask = (probs > threshold).astype(np.uint8) * 255
    save_mask(mask, output_path)
    postprocess_ms = (time.perf_counter() - post_start) * 1000.0

    report = {
        "runtime": runtime,
        "backend": backend_name,
        "delegate_library": delegate_library,
        "model": str(model_path),
        "image": str(image_path),
        "output": str(output_path),
        "threshold": threshold,
        "mask_shape": list(mask.shape),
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
        "timing_ms": {
            "preprocess": preprocess_ms,
            "inference": inference_ms,
            "postprocess": postprocess_ms,
            "total": preprocess_ms + inference_ms + postprocess_ms,
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
