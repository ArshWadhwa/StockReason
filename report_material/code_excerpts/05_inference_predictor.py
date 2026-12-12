# Archived excerpt. For active implementations, see docs/ACTIVE_CODE_MAP.md.
"""
Code Excerpt: StockReason Unified Inference Predictor & Fail-Safe Fallback
Source: src/inference/predictor.py
"""

from typing import Dict, Optional
import numpy as np
from src.utils.calendar import get_target_trading_date
from src.inference.forecast import ForecastResponse
from src.inference.model_loader import ModelLoader

class StockReasonPredictor:
    """Production inference engine with automated fail-safe fallback to No-Change baseline."""
    def __init__(self, model_type: str = "baseline", models_dir: Optional[str] = None):
        self.model_type = model_type
        self.loader = ModelLoader(models_dir) if models_dir else ModelLoader()
        self.baseline = self.loader.load_baseline(horizon=21)
        self.lgb_model = self.loader.load_lightgbm() if model_type in ["lightgbm", "best"] else None

    def predict_single(self, symbol: str, close: float, features=None, reference_date=None, horizon=21) -> ForecastResponse:
        warnings = []
        target_date = get_target_trading_date(start_date=reference_date, horizon_days=horizon)

        pred_ret = 0.0
        model_name = "NoChangeRandomWalk"
        model_status = "STATISTICAL_BASELINE_FALLBACK"

        # Check if requested model features are complete
        if self.model_type == "lightgbm" and self.lgb_model is not None and features is not None:
            feats = self.lgb_model.feature_names
            missing = [f for f in feats if f not in features]
            if len(missing) == 0:
                X = np.array([[features[f] for f in feats]], dtype=np.float32)
                raw_p = float(self.lgb_model.predict(X)[0])
                pred_ret = float(np.expm1(raw_p)) if abs(raw_p) < 1.0 else raw_p
                model_name = "LightGBM_21d"
                model_status = "EXPERIMENTAL_NOT_PROMOTED"
                warnings.append("Model is experimental; nominal price error does not beat No-Change baseline.")
            else:
                warnings.append(f"Missing {len(missing)} required features. Fell back to statistical baseline.")

        # Reconstruct nominal price
        pred_price = close * (1.0 + pred_ret)

        return ForecastResponse(
            symbol=symbol,
            target_horizon_days=horizon,
            target_trading_date=target_date,
            reference_close_price=round(close, 2),
            predicted_price=round(pred_price, 2),
            predicted_return=round(pred_ret, 4),
            model_name=model_name,
            model_status=model_status,
            warnings=warnings,
        )
