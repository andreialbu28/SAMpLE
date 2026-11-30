"""
sample_ml — Python side of SAMpLE (SystemC-AMS Machine LEarning framework).

    sample_ml.preprocessing   raw CSV → cleaned, feature-engineered CSV (+ chronological split)
    sample_ml.training        reference offline training (ARX, RF, XGBoost, LSTM) → ONNX artefact
    sample_ml.artifact        package ANY ONNX model as a SAMpLE deployment artefact

The artefacts are consumed by the C++ library (sample::MLModule, "onnx" backend).
"""

__version__ = "1.0.0"

from .artifact import write_artifact, write_sim_config  # noqa: F401
from .config import load_config  # noqa: F401
