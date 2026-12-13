"""Known integrity issues recorded in the accepted dashboard audit."""

ANOMALIES = {
    "2026-12-11": {
        "INTERARCH": {
            "date": "2026-11-25",
            "action_date": "2026-11-30",
            "reason": "The 25 November return mixes price bases around a verified split. Estimates consuming that observation are under review.",
            "affected_modules": ["volatility", "downside_floor", "liquidity", "model_rank"],
        },
    },
}
