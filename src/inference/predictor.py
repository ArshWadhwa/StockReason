"""Named 21-session forecast and ranking inference."""

import json
from typing import Dict, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.inference.forecast import ForecastResponse
from src.inference.model_loader import ModelLoader
from src.inference.releases import active_release, ReleaseError
from src.utils.calendar import get_target_trading_date


def named_matrix(frame, features):
    """Use native NaNs for known inputs; reject missing or anonymous schemas."""
    if not features or not frame.columns.is_unique or not set(features).issubset(frame):
        return None
    if any(name.isdigit() or name.startswith("Column_") for name in features):
        return None
    return frame[features].astype("float32").replace([np.inf, -np.inf], np.nan)


class StockReasonPredictor:
    """Keep the verified price baseline available independently of research models."""

    def __init__(
        self,
        model_type: str = "baseline",
        models_dir: Optional[str] = None,
        is_probability_calibrated: bool = False,
    ):
        self.model_type = model_type
        self.loader = ModelLoader(models_dir) if models_dir else ModelLoader()
        self.is_probability_calibrated = is_probability_calibrated
        self.baseline = self.loader.load_baseline(horizon=21)
        self.valid_from = None
        try:
            _, directory, manifest = active_release(self.loader.models_dir)
            self.loader = ModelLoader(directory)
            if manifest.get("valid_from"):
                self.valid_from = pd.Timestamp(manifest["valid_from"])
        except ReleaseError:
            if model_type != "baseline":
                raise
        models_available = self.valid_from is not None
        self.lgb_model = None
        self.cb_model = None
        if models_available and model_type in {"lightgbm", "best"}:
            self.lgb_model = self.loader.load_lightgbm()
        if models_available and model_type == "catboost":
            self.cb_model = self.loader.load_catboost()
        self._excess_model = None
        self._calibration = None

    def _dates_ready(self, dates) -> bool:
        observations = pd.to_datetime(dates, errors="coerce", utc=True)
        if self.valid_from is None:
            return False
        return bool((observations >= self.valid_from.tz_localize("UTC")).all())

    def predict_dataframe(self, df: pd.DataFrame, horizon: int = 21, close_col: str = "close") -> pd.DataFrame:
        """Forecast from features already constructed at the observation time."""
        out = df.copy()
        model = self.lgb_model or self.cb_model
        usable = model is not None and horizon == 21 and "date" in out and self._dates_ready(out.date)
        matrix = named_matrix(out, model.feature_names) if usable else None
        if matrix is not None and len(matrix):
            pred_ret = np.expm1(model.predict(matrix))
            pred_price = out[close_col].to_numpy() * (1 + pred_ret)
        else:
            pred_ret, pred_price = self.baseline.predict(out, close_col=close_col)
        out[f"pred_ret_{horizon}d"] = pred_ret
        out[f"pred_price_{horizon}d"] = pred_price
        return out

    def _calibrated_excess(self, frame):
        if "date" not in frame or not self._dates_ready(frame.date):
            return None
        if self._excess_model is None:
            path = self.loader.models_dir / "excess_calibration_21d.json"
            model_path = self.loader.models_dir / "excess_classifier_21d.txt"
            if not path.is_file() or not model_path.is_file():
                return None
            calibration = json.loads(path.read_text())
            if not self.is_probability_calibrated or not calibration.get("approved", False):
                return None
            self._excess_model = lgb.Booster(model_file=str(model_path))
            self._calibration = calibration
        matrix = named_matrix(frame, self._excess_model.feature_name())
        if matrix is None or matrix.empty:
            return None
        raw = self._excess_model.predict(matrix)
        probability = np.interp(raw, self._calibration["x"], self._calibration["y"])
        return raw, probability

    def rank_dataframe(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Assign conviction only within the observable, point-in-time liquid cohort."""
        if not {"date", "symbol", "liquid"}.issubset(frame):
            raise ValueError("Ranking requires date, symbol, and the point-in-time liquidity flag")
        if frame.duplicated(["date", "symbol"]).any():
            raise ValueError("Ranking requires unique date/symbol rows")
        out = frame.copy()
        out["probability_positive_excess_return"] = np.nan
        out["signal"] = "ABSTAIN"
        positions = np.flatnonzero(out.liquid.eq(True).to_numpy())
        cohort = out.iloc[positions].copy()
        cohort["_row"] = positions
        result = self._calibrated_excess(cohort)
        if result is None:
            return out
        raw, probability = result
        cohort = cohort.assign(raw=raw, probability=probability).sort_values(
            ["date", "probability", "raw", "symbol"], kind="stable"
        )
        group = cohort.groupby("date")
        index = group.cumcount()
        size = group.symbol.transform("size")
        tail = (size * .2).astype(int)
        out.iloc[cohort._row, out.columns.get_loc("probability_positive_excess_return")] = cohort.probability.to_numpy()
        out.iloc[cohort._row, out.columns.get_loc("signal")] = np.select(
            [index < tail, index >= size-tail], ["BOTTOM", "TOP"], default="ABSTAIN"
        )
        return out

    def predict_single(
        self, symbol: str, close: float, features: Optional[Dict[str, float]] = None,
        reference_date: Optional[str] = None, horizon: int = 21,
    ) -> ForecastResponse:
        if close <= 0 or not np.isfinite(close):
            raise ValueError(f"Invalid reference price for {symbol}: {close}")
        target_date = get_target_trading_date(start_date=reference_date, horizon_days=horizon)
        model = self.lgb_model or self.cb_model
        warnings = []
        if target_date is None:
            warnings.append("Target date is unavailable beyond observed exchange sessions.")
        pred_ret = 0.0
        model_name = "NoChangeRandomWalk"
        status = "STATISTICAL_BASELINE_FALLBACK"
        prob = None
        observation = reference_date or pd.Timestamp.now(tz="Asia/Kolkata").date().isoformat()
        if horizon == 21 and features is not None and self._dates_ready([observation]):
            frame = pd.DataFrame([features]).assign(date=observation)
            matrix = named_matrix(frame, model.feature_names) if model is not None else None
            if matrix is not None:
                pred_ret = float(np.expm1(model.predict(matrix)[0]))
                model_name = "LightGBM_21d" if self.lgb_model is not None else "CatBoost_21d"
                status = "EXPERIMENTAL_NOT_PROMOTED"
            calibrated = self._calibrated_excess(frame)
            if calibrated is not None:
                prob = float(calibrated[1][0])
        if self.model_type != "baseline" and model_name == "NoChangeRandomWalk":
            warnings.append("A matching named 21-session feature record is unavailable. Served the statistical baseline.")
        if prob is None:
            warnings.append("Probability is suppressed pending out-of-sample calibration approval.")
        return ForecastResponse(
            symbol=symbol,target_horizon_days=horizon,target_trading_date=target_date,
            reference_close_price=round(close,2),predicted_price=round(close*(1+pred_ret),2),
            predicted_return=round(pred_ret,4),model_name=model_name,model_status=status,
            probability_positive_excess_return=prob,warnings=warnings,
        )
