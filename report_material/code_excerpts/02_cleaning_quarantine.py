# Archived excerpt. For active implementations, see docs/ACTIVE_CODE_MAP.md.
"""
Code Excerpt: Corporate Action Discrepancy Quarantine Gate
Source: src/preprocessing/corporate_actions.py
"""

from typing import Tuple, Dict, Any
import pandas as pd

def quarantine_unreconciled_target_discrepancies(
    df: pd.DataFrame,
    horizon: int = 21,
    tolerance: float = 0.05,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Identifies and quarantines observations where nominal price ratio
    diverges from recorded economic total return by more than 5%.
    Prevents artificial loss spikes from unadjusted stock splits and bonus issues.
    """
    valid_mask = pd.Series(True, index=df.index)
    target_price_col = f"target_price_{horizon}d"
    economic_ret_col = f"target_return_{horizon}d"

    if target_price_col in df.columns and economic_ret_col in df.columns and "close" in df.columns:
        nominal_ret = (df[target_price_col] / df["close"]) - 1.0
        discrepancy = (df[economic_ret_col] - nominal_ret).abs()
        # Quarantine rows where discrepancy exceeds 5% tolerance
        unreconciled = discrepancy > tolerance
        valid_mask = ~unreconciled

    df[f"is_nominal_target_valid_{horizon}d"] = valid_mask
    return df, {
        "horizon": horizon,
        "total_rows": len(df),
        "valid_rows": int(valid_mask.sum()),
        "quarantined_rows": int((~valid_mask).sum()),
    }
