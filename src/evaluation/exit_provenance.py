"""Describe which archived returns can support a holding-period replay."""

import numpy as np

TARGET = "target_return_nominal_21d"


def extreme_nominal_mask(frame):
    nominal = frame[TARGET]
    return nominal.ge(1) | nominal.le(-.5)


def audit_exits(frame):
    nominal = frame[TARGET]
    available = np.isfinite(frame.execution_return)
    return {
        "return_type": "nominal_close_to_close_21_exchange_sessions",
        "execution_return_type": "adjusted_open_ratio_21_exchange_sessions",
        "exit_provenance": "paired adjusted opens; economic proceeds and fills not established",
        "rows": len(frame),
        "paired_adjusted_open_rows": int(available.sum()),
        "unknown_execution_proceeds": int((~available).sum()),
        "nominal_gain_at_least_100_pct": int(nominal.ge(1).sum()),
        "nominal_loss_at_least_50_pct": int(nominal.le(-.5).sum()),
    }


def excluding_extreme(frame):
    """Ex-post cash stress, not an implementable formation criterion."""
    return frame.assign(execution_return=frame.execution_return.mask(extreme_nominal_mask(frame)))
