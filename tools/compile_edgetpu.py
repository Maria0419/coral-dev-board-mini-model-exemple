import argparse
import json
import shutil
import subprocess
from pathlib import Path

from config_utils import load_config_with_base, resolve_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/compile_edgetpu_template.yaml")
    parser.add_argument("--tflite", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--compiler", default=None)
    args = parser.parse_args()

    config_path, _, cfg = load_config_with_base(args.config, "compile")
    model_path = resolve_path(config_path, args.tflite or cfg.get("tflite", "../artifacts/model.tflite"))
    output_dir = resolve_path(config_path, args.output_dir or cfg.get("output_dir", "../artifacts"))
    report_path = resolve_path(config_path, cfg.get("report", "../artifacts/compile_report.json"))
    compiler_value = args.compiler or cfg.get("compiler", "edgetpu_compiler")
    compiler_path = resolve_path(config_path, compiler_value)
    compiler = str(compiler_path) if compiler_path is not None and compiler_path.exists() else str(compiler_value)
    compiler_args = [str(arg) for arg in cfg.get("compiler_args", [])]

    if model_path is None or output_dir is None or report_path is None:
        raise ValueError("tflite, output_dir, and report must resolve to real paths")

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    command = [compiler, "-o", str(output_dir), *compiler_args, str(model_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)

    compiled_model = output_dir / f"{model_path.stem}_edgetpu.tflite"
    promoted_output = resolve_path(config_path, cfg.get("promote_output"))
    if promoted_output is not None and compiled_model.exists():
        promoted_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(compiled_model, promoted_output)

    report = {
        "command": command,
        "model": str(model_path),
        "output_dir": str(output_dir),
        "compiled_model": str(compiled_model),
        "compiled_model_exists": compiled_model.exists(),
        "promote_output": str(promoted_output) if promoted_output is not None else None,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    if result.returncode != 0:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
