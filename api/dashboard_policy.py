"""Text policy for the versioned research surface and untrusted archive copy."""
import re

FORBIDDEN = re.compile(
    r"\b(?:buy|sell|hold|avoid|target price|expected return|probability of going up|prob_up|"
    r"predicts prices|guaranteed|live|real[- ]time|long[- ]short sharpe|price[- ]forecast accuracy)\b"
    r"|\bconfidence\b[^\n]{0,24}%", re.IGNORECASE,
)
