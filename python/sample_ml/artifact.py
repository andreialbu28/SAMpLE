"""
artifact.py — SAMpLE deployment artefacts for the C++ "onnx" backend.

A deployment artefact is a directory that sample::MLModule can load with a
config whose model section is just {"backend": "onnx", "artifacts_dir": ...}:

    model.onnx                ONNX graph, input [batch, F] or [batch, W, F], one output value
    norm_features_mean.txt    mean of each input feature (one per line, F lines)
    norm_features_std.txt     std  of each input feature
    norm_target_params.txt    target mean and std (2 lines)
    feature_names.txt         input column order (F lines)
    sim_config.json           ready-to-run config for sample_sim (paths relative to the directory)

The C++ side standardises each feature vector with mean/std before inference
and de-standardises the output with the target parameters. A model trained on
raw values simply uses mean 0 / std 1 (the defaults of write_artifact).
"""

import json
import shutil
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np


def write_artifact(
    out_dir,
    onnx_model,
    feature_names: Sequence[str],
    feature_mean: Optional[Iterable[float]] = None,
    feature_std: Optional[Iterable[float]] = None,
    target_mean: float = 0.0,
    target_std: float = 1.0,
    target_col: Optional[str] = None,
    test_csv: Union[str, Path, None] = None,
    model_type: str = "",
    period_sec: float = 0.0,
    onnx_filename: str = "model.onnx",
    validation: Optional[dict] = None,
) -> Path:
    """
    Package a model trained with any toolchain as a SAMpLE deployment artefact.

    onnx_model   path to an .onnx file, or an onnx.ModelProto
    test_csv     optional CSV (with the feature columns and `target_col`) copied
                 next to the model as test_set.csv and used by sim_config.json
    Returns the artefact directory.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(feature_names)
    mean = np.zeros(n) if feature_mean is None else np.asarray(list(feature_mean), dtype=float)
    std = np.ones(n) if feature_std is None else np.asarray(list(feature_std), dtype=float)
    if mean.shape != (n,) or std.shape != (n,):
        raise ValueError(f"feature_mean/feature_std must have {n} values (one per feature)")

    if isinstance(onnx_model, (str, Path)):
        if Path(onnx_model).resolve() != (out / onnx_filename).resolve():
            shutil.copyfile(onnx_model, out / onnx_filename)
    else:
        import onnx
        onnx.save(onnx_model, str(out / onnx_filename))

    np.savetxt(out / "norm_features_mean.txt", mean)
    np.savetxt(out / "norm_features_std.txt", std)
    np.savetxt(out / "norm_target_params.txt", np.array([target_mean, target_std]))
    (out / "feature_names.txt").write_text("\n".join(feature_names) + "\n")
    if test_csv is not None and Path(test_csv).resolve() != (out / "test_set.csv").resolve():
        shutil.copyfile(test_csv, out / "test_set.csv")

    write_sim_config(out, target_col=target_col or "", model_type=model_type,
                     period_sec=period_sec, onnx_filename=onnx_filename,
                     validation=validation)
    return out


def write_sim_config(
    artifact_dir,
    target_col: str,
    model_type: str = "",
    period_sec: float = 0.0,
    onnx_filename: Optional[str] = None,
    validation: Optional[dict] = None,
    output_csv: str = "sim_predictions.csv",
) -> Path:
    """
    Write sim_config.json in `artifact_dir`. All paths are relative to that
    directory, so the artefact can be moved or shared as a whole.
    """
    d = Path(artifact_dir)
    model = {"backend": "onnx", "type": model_type, "artifacts_dir": "."}
    if onnx_filename:
        model["onnx_path"] = onnx_filename
    cfg = {
        "model": model,
        "dataset": {
            "csv_path": "test_set.csv" if (d / "test_set.csv").exists() else "",
            "target_col": target_col,
            "feature_names_file": "feature_names.txt",
        },
        "simulation": {"period_sec": period_sec, "max_samples": -1, "output_csv": output_csv},
        "validation": validation or {},
        "debug": {"every_n_samples": 0, "verbose": False},
    }
    path = d / "sim_config.json"
    path.write_text(json.dumps(cfg, indent=4) + "\n")
    return path
