"""Memuat satu versi model dan menghitung peluang keluhan."""
import json
from dataclasses import dataclass
from pathlib import Path

import joblib

VERSIONS = ("stabil", "kandidat")
MODELS = Path(__file__).resolve().parents[1] / "models"


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


@dataclass(frozen=True)
class Predictor:
    model: object
    threshold: float
    version: str

    def predict_proba(self, text: str) -> float:
        return float(self.model.predict_proba([normalize_text(text)])[0, 1])


def load_predictor(version: str, root: Path = MODELS) -> Predictor:
    if version not in VERSIONS:
        raise ValueError(f"MODEL_VERSION harus salah satu dari {VERSIONS}, bukan {version!r}")
    folder = Path(root) / version
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return Predictor(joblib.load(folder / "model.joblib"), meta["threshold"], version)
