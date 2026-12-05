"""Explicit Brush training process with logs, failure state and artifact validation."""

import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np


def _stage_brush_dataset(dataset, destination, model, names, eval_split_every):
    """Use unique flat names: Brush mask lookup and eval export discard directories."""
    for folder in ("images", "sparse"):
        (destination / folder).mkdir(parents=True)
    masked = (dataset / "masks").exists()
    if masked:
        (destination / "masks").mkdir()
    images = {image.name: image for image in model.images.values()}
    rows = []
    for index, name in enumerate(names):
        image = images[name]
        camera = model.cameras[image.camera_id]
        flat = f"view{index:06d}{Path(name).suffix.lower()}"
        row = {
            "source": name,
            "renderer": flat,
            "render": f"view{index:06d}.png",
            "split": "train",
        }
        if index % eval_split_every == 0:
            row["split"] = "evaluation"
        for folder in ("images", "masks") if masked else ("images",):
            path = (dataset / folder / name).resolve()
            if not path.is_relative_to(dataset / folder) or not path.is_file():
                raise ValueError("dataset image or mask unavailable or outside its directory")
            data = path.read_bytes()
            pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if pixels is None or pixels.shape[:2] != (camera.height, camera.width):
                raise ValueError("dataset image or mask size differs from camera")
            if folder == "masks" and (pixels.ndim != 2 or not set(np.unique(pixels)) <= {0, 255}):
                raise ValueError("dataset masks must be binary grayscale")
            (destination / folder / flat).write_bytes(data)
            row[folder + "_sha256"] = hashlib.sha256(data).hexdigest()
        image.name = flat
        rows.append(row)
    model.write(destination / "sparse")
    return rows


def inspect_gaussian_ply(path):
    """Require an actual Gaussian PLY, rather than accepting an ordinary point cloud."""
    with Path(path).open("rb") as stream:
        lines = []
        for _ in range(256):
            line = stream.readline(4096)
            lines.append(line.decode("ascii", errors="strict").strip())
            if line == b"end_header\n" or line == b"end_header\r\n":
                break
        else:
            raise ValueError("PLY header missing or too long")
        if not lines or lines[0] != "ply":
            raise ValueError("not a PLY file")
        count = next(
            (int(line.split()[-1]) for line in lines if line.startswith("element vertex ")), 0
        )
        fields = {line.split()[-1] for line in lines if line.startswith("property ")}
        required = {
            "x",
            "y",
            "z",
            "f_dc_0",
            "f_dc_1",
            "f_dc_2",
            "opacity",
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
        }
        if count <= 0 or not required <= fields:
            raise ValueError("empty or non-Gaussian PLY")
        properties = [line.split() for line in lines if line.startswith("property ")]
        if "format binary_little_endian 1.0" in lines:
            if any(len(p) != 3 or p[1] not in ("float", "float32") for p in properties):
                raise ValueError("unsupported Gaussian vertex property type")
            if Path(path).stat().st_size - stream.tell() < count * len(properties) * 4:
                raise ValueError("truncated Gaussian vertex data")
            remaining = count * len(properties)
            while remaining:
                values = np.fromfile(stream, dtype="<f4", count=min(remaining, 1_000_000))
                if not len(values) or not np.isfinite(values).all():
                    raise ValueError("nonfinite or incomplete Gaussian vertex data")
                remaining -= len(values)
        elif "format ascii 1.0" in lines:
            for _ in range(count):
                values = stream.readline().split()
                if len(values) != len(properties):
                    raise ValueError("truncated Gaussian vertex data")
                if not np.isfinite(np.asarray(values, dtype=float)).all():
                    raise ValueError("nonfinite Gaussian vertex data")
        else:
            raise ValueError("unsupported Gaussian PLY format")
    return {"gaussians": count, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def train_gaussian_splats(
    dataset,
    output,
    *,
    executable,
    steps=3000,
    max_resolution=1024,
    max_splats=500000,
    eval_every=500,
    eval_split_every=8,
    refine_every=None,
    timeout_s=None,
    environment=None,
    initial_gaussians=None,
    start_step=0,
    initialization_provenance=None,
    regularization=None,
    learning_rates=None,
):
    """Train with a caller-provided Brush executable; no downloads or shell commands.

    Brush selects the GPU/backend. ``environment`` can select a verified Vulkan
    device on AMD/Intel or CPU. Held-out render metrics do not prove full coverage,
    metric scale or robot collision geometry. New output is always required.
    ``initial_gaussians`` explicitly seeds from a validated Gaussian PLY with
    caller-supplied provenance. ``start_step`` offsets iteration indices and ``steps``
    is its exclusive end, not a count of additional updates. Optimizer and random
    state are new; this is not an exact continuation of the original training.
    ``regularization`` explicitly overrides Brush's ``opac_loss_weight``,
    ``scale_loss_weight`` (0..1), or ``aux_loss_time`` (0..2). Omitted keys
    preserve executable defaults. Its schedule uses the global step/steps ratio,
    including ``start_step``; it is not restarted at the beginning of this call.
    ``learning_rates`` accepts the Brush ``lr_mean``, ``lr_mean_end``,
    ``lr_coeffs_dc``, ``lr_opac``, ``lr_scale``, ``lr_scale_end`` and
    ``lr_rotation`` options, each finite in (0, 1]. Omitted keys retain executable
    defaults. Brush 0.3 creates fresh learning-rate decay schedulers even with
    ``start_step``; overriding rates does not restore optimizer/scheduler state.
    """
    import pycolmap

    for value, lower in (
        (steps, 1),
        (max_resolution, 64),
        (max_splats, 1),
        (eval_every, 1),
        (eval_split_every, 2),
    ):
        if type(value) is not int or value < lower:
            raise ValueError("invalid Gaussian training option")
    if refine_every is not None and (type(refine_every) is not int or refine_every < 1):
        raise ValueError("refine_every must be a positive integer or None")
    if type(start_step) is not int or not 0 <= start_step < steps:
        raise ValueError("start_step must be an integer within [0, steps)")
    regularization_limits = {
        "opac_loss_weight": 1.0,
        "scale_loss_weight": 1.0,
        "aux_loss_time": 2.0,
    }
    if regularization is None:
        regularization = {}
    if not isinstance(regularization, dict) or regularization.keys() - regularization_limits.keys():
        raise ValueError("regularization must contain only supported Brush loss options")
    for key, value in regularization.items():
        if (
            type(value) not in (int, float)
            or not 0 <= value <= regularization_limits[key]
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"regularization {key} must be finite within [0, {regularization_limits[key]}]"
            )
    regularization = {key: float(value) for key, value in regularization.items()}
    rate_keys = (
        "lr_mean",
        "lr_mean_end",
        "lr_coeffs_dc",
        "lr_opac",
        "lr_scale",
        "lr_scale_end",
        "lr_rotation",
    )
    if learning_rates is None:
        learning_rates = {}
    if not isinstance(learning_rates, dict) or learning_rates.keys() - set(rate_keys):
        raise ValueError("learning_rates must contain only supported Brush rate options")
    for key, value in learning_rates.items():
        if type(value) not in (int, float) or not 0 < value <= 1 or not math.isfinite(value):
            raise ValueError(f"learning_rates {key} must be finite within (0, 1]")
    learning_rates = {key: float(value) for key, value in learning_rates.items()}
    initialization = None
    initial_data = None
    if initial_gaussians is None:
        if start_step or initialization_provenance is not None:
            raise ValueError("initial_gaussians required for schedule offset or provenance")
    else:
        if not isinstance(initialization_provenance, dict) or not initialization_provenance:
            raise ValueError("initialization_provenance must be a nonempty JSON object")
        provenance = json.loads(json.dumps(initialization_provenance, allow_nan=False))
        initial_path = Path(initial_gaussians).resolve()
        initialization = inspect_gaussian_ply(initial_path)
        initial_data = initial_path.read_bytes()
        if hashlib.sha256(initial_data).hexdigest() != initialization["sha256"]:
            raise ValueError("initial Gaussian PLY changed during validation")
        initialization.update(
            source=str(initial_path),
            staged="brush-input/init.ply",
            provenance=provenance,
            optimizer_state_restored=False,
            random_state_restored=False,
        )
    dataset, output, executable = map(lambda p: Path(p).resolve(), (dataset, output, executable))
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("Brush executable is unavailable")
    model = pycolmap.Reconstruction(dataset / "sparse")
    names = sorted(model.images[i].name for i in model.reg_image_ids())
    if len(set(names)) != len(names):
        raise ValueError("dataset image names must be unique")
    if len(names) < max(3, eval_split_every) or model.num_points3D() == 0:
        raise ValueError("need nonempty geometry, training views and held-out views")
    for name in names:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not (dataset / "images" / path).is_file():
            raise ValueError("dataset references unavailable or unsafe image")
    if (dataset / "init.ply").exists():
        raise ValueError("dataset init.ply is ambiguous; pass initial_gaussians separately")
    output.mkdir(parents=True, exist_ok=False)
    renderer_dataset = output / "brush-input"
    export = output / "exports"
    period = min(eval_every, steps)
    command = [
        str(executable),
        str(renderer_dataset),
        "--total-steps",
        str(steps),
        "--export-every",
        str(period),
        "--export-path",
        str(export),
        "--eval-every",
        str(period),
        "--eval-split-every",
        str(eval_split_every),
        "--eval-save-to-disk",
        "--max-resolution",
        str(max_resolution),
        "--max-splats",
        str(max_splats),
    ]
    if refine_every is not None:
        command.extend(["--refine-every", str(refine_every)])
    if start_step:
        command.extend(["--start-iter", str(start_step)])
    for key in regularization_limits:
        if key in regularization:
            command.extend(["--" + key.replace("_", "-"), str(regularization[key])])
    for key in rate_keys:
        if key in learning_rates:
            command.extend(["--" + key.replace("_", "-"), str(learning_rates[key])])
    record = {
        "status": "starting",
        "command": command,
        "steps_requested": steps,
        "start_step": start_step,
        "updates_requested": steps - start_step,
        "initialization": initialization,
        "regularization": regularization,
        "learning_rates": learning_rates,
        "input_views": names,
        "renderer_dataset": "brush-input",
        "dataset_sha256": {
            str(path.relative_to(dataset)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(dataset.rglob("*"))
            if path.is_file() and path.parts[len(dataset.parts)] in ("sparse", "images", "masks")
        },
        "metric_scale_verified": False,
        "coverage_verified": False,
        "executable_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
    }
    path = output / "training.json"

    def save():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(path)

    save()
    child = None
    try:
        record["renderer_views"] = _stage_brush_dataset(
            dataset, renderer_dataset, model, names, eval_split_every
        )
        if initial_data is not None:
            (renderer_dataset / "init.ply").write_bytes(initial_data)
        save()
        with (output / "training.log").open("w") as log:
            child = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, **(environment or {})},
            )
            record.update(status="training", pid=child.pid)
            save()
            code = child.wait(timeout=timeout_s)
        record["exit_code"] = code
        if code:
            raise RuntimeError(f"Brush exited with {code}; see training.log")
        # Brush pads intermediate checkpoints to the total-step digit count.
        # The final checkpoint therefore has exactly the total step count.
        artifact = export / f"export_{steps}.ply"
        record["artifact"] = str(artifact.relative_to(output))
        record.update(inspect_gaussian_ply(artifact))
        text = (output / "training.log").read_text(errors="replace")
        record["render_evaluations"] = [
            {"step": int(step), "psnr": float(psnr), "ssim": float(ssim)}
            for step, psnr, ssim in re.findall(
                r"Eval iter (\d+): PSNR ([\d.]+), ssim ([\d.]+)", text
            )
        ]
        record["status"] = "trained"
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        record.update(status="failed", error=str(exc))
        raise
    finally:
        save()
    return record
