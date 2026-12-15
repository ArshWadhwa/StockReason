"""Strict six-engine production model registry and inference runtime."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

APPROVED_ENGINE_IDS = (
    "overall_volatility_v1",
    "overnight_volatility_v1",
    "liquidity_risk_v1",
    "settlement_delivery_v1",
    "downside_floor_v1",
    "return_ranking_v1",
)

DEFAULT_RELEASE_DIR = (
    Path(__file__).resolve().parents[2] / "models" / "releases" / "v0.14.1-rc1"
)


class RegistryError(RuntimeError):
    """Raised when the strict six-engine registry or artifact contract fails."""


class SixEngineRegistry:
    """Strict allowlist loader and predictor for the six approved StockReason engines."""

    def __init__(self, release_dir: Path | str = DEFAULT_RELEASE_DIR):
        self.release_dir = Path(release_dir)
        manifest_path = self.release_dir / "release_manifest.json"
        if not manifest_path.is_file():
            raise RegistryError(f"Missing release manifest: {manifest_path}")
        self.manifest: Dict[str, Any] = json.loads(manifest_path.read_text())
        engines = self.manifest.get("engines", {})
        if tuple(engines.keys()) != APPROVED_ENGINE_IDS:
            raise RegistryError(
                f"Registry allowlist mismatch: expected {APPROVED_ENGINE_IDS}, got {tuple(engines.keys())}"
            )
        if tuple(self.manifest.get("strict_allowlist", ())) != APPROVED_ENGINE_IDS:
            raise RegistryError("Manifest strict_allowlist does not match approved six engines")
        self._boosters: Dict[str, lgb.Booster] = {}
        self.loaded_model_identities: List[str] = []

    def engine_spec(self, engine_id: str) -> Dict[str, Any]:
        if engine_id not in APPROVED_ENGINE_IDS:
            raise RegistryError(f"Engine '{engine_id}' is not in the approved six-engine allowlist")
        return self.manifest["engines"][engine_id]

    def load_engine(self, engine_id: str) -> lgb.Booster:
        spec = self.engine_spec(engine_id)
        if engine_id in self._boosters:
            return self._boosters[engine_id]
        artifact_name = spec["artifact"]
        if artifact_name != Path(artifact_name).name:
            raise RegistryError(f"Invalid artifact path: {artifact_name}")
        artifact_path = self.release_dir / artifact_name
        if not artifact_path.is_file():
            raise RegistryError(f"Missing model artifact: {artifact_path}")
        actual_sha = sha256(artifact_path.read_bytes()).hexdigest()
        if actual_sha != spec["sha256"]:
            raise RegistryError(f"SHA-256 mismatch for {engine_id}: {actual_sha} != {spec['sha256']}")
        booster = lgb.Booster(model_file=str(artifact_path))
        actual_features = booster.feature_name()
        expected_features = spec["features"]
        if actual_features != expected_features or len(actual_features) != spec["num_features"]:
            raise RegistryError(
                f"Feature schema mismatch for {engine_id}: "
                f"expected {len(expected_features)} features, got {len(actual_features)}"
            )
        self._boosters[engine_id] = booster
        ident = spec["artifact_identity"]
        if ident not in self.loaded_model_identities:
            self.loaded_model_identities.append(ident)
        return booster

    def load_all(self) -> Dict[str, lgb.Booster]:
        return {engine_id: self.load_engine(engine_id) for engine_id in APPROVED_ENGINE_IDS}

    def predict(
        self,
        engine_id: str,
        features: pd.DataFrame,
        *,
        require_exact_column_order: bool = False,
    ) -> np.ndarray:
        spec = self.engine_spec(engine_id)
        booster = self.load_engine(engine_id)
        expected = spec["features"]
        if not isinstance(features, pd.DataFrame):
            raise RegistryError("Features must be provided as a named pandas DataFrame")
        if not features.columns.is_unique:
            raise RegistryError(f"Duplicate feature columns in input for {engine_id}")
        missing = [col for col in expected if col not in features.columns]
        if missing:
            raise RegistryError(f"Missing required features for {engine_id}: {missing}")
        if require_exact_column_order and list(features.columns) != expected:
            raise RegistryError(f"Feature column order mismatch for {engine_id}")

        matrix = features[expected].to_numpy(dtype=np.float32, copy=True)
        if np.isinf(matrix).any():
            raise RegistryError(f"Infinite feature values rejected for {engine_id}")

        raw = booster.predict(matrix)
        if not np.isfinite(raw).all():
            raise RegistryError(f"Non-finite raw predictions from {engine_id}")

        transform = spec["transform"]
        t_type = transform["type"]
        if t_type == "exp_clip":
            out = np.maximum(np.exp(raw), float(transform["min_value"]))
        elif t_type == "exp_duan_smear_clip":
            smear = float(spec["calibration"]["duan_smear_factor"])
            out = np.maximum(np.exp(raw) * smear, float(transform["min_value"]))
        elif t_type == "probability_clip":
            out = np.clip(raw, float(transform["min_value"]), float(transform["max_value"]))
        elif t_type == "location_scale_multiply":
            scale_col = transform["scale_feature"]
            rv = features[scale_col].to_numpy(dtype=np.float64)
            scale = np.maximum(
                rv * np.sqrt(float(transform["horizon_sessions"])),
                float(transform["scale_floor"]),
            )
            out = raw * scale
        elif t_type == "identity":
            out = raw.astype(np.float64)
        else:
            raise RegistryError(f"Unknown transform type '{t_type}' for {engine_id}")

        if not np.isfinite(out).all():
            raise RegistryError(f"Non-finite transformed predictions from {engine_id}")
        return out

    def predict_all(self, features: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Execute all six approved engines once and return their transformed predictions."""
        return {engine_id: self.predict(engine_id, features) for engine_id in APPROVED_ENGINE_IDS}
