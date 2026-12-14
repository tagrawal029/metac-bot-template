"""Anti-herd calibration for binary forecasts.

Why: LLM forecasting bots share the same errors. "The Oracle's Fingerprint"
(arXiv 2605.00844) found GPT-4o, Claude and Gemini errors correlate at
r = 0.77 and all lean towards "Yes" (+0.07 to +0.14). Metaculus's own bot
tournament reviews found bots cluster near 50% (bots saying 29% saw ~12%
happen) and 62% of Summer 2026 binary questions resolved No. Scores are
relative to the other bots, so removing the shared bias is a direct edge.

The correction is a two-parameter logistic map applied to the model's raw
probability:  p' = sigmoid(SLOPE * logit(p) + SHIFT)
  SHIFT < 0 removes the shared yes-bias.
  SLOPE > 1 pushes forecasts away from the 50% cluster.
Defaults are deliberately conservative; both can be overridden with the
ANTI_HERD_SLOPE / ANTI_HERD_SHIFT environment variables (set SLOPE=1 and
SHIFT=0 to switch the correction off).
"""

import math
import os

DEFAULT_SLOPE = 1.15
DEFAULT_SHIFT = -0.35
FLOOR, CEIL = 0.01, 0.99


def _params() -> tuple[float, float]:
    slope = float(os.getenv("ANTI_HERD_SLOPE", DEFAULT_SLOPE))
    shift = float(os.getenv("ANTI_HERD_SHIFT", DEFAULT_SHIFT))
    return slope, shift


def calibrate(p: float, slope: float | None = None, shift: float | None = None) -> float:
    """Map a raw LLM probability to an anti-herd calibrated probability."""
    default_slope, default_shift = _params()
    slope = default_slope if slope is None else slope
    shift = default_shift if shift is None else shift
    p = min(max(p, 1e-4), 1 - 1e-4)
    z = slope * math.log(p / (1 - p)) + shift
    out = 1 / (1 + math.exp(-z))
    return min(max(out, FLOOR), CEIL)


def explanation(raw: float, adjusted: float) -> str:
    """Text appended to the published reasoning so the comment reflects
    exactly what the bot did (required by tournament rules)."""
    slope, shift = _params()
    return (
        "\n\n**Calibration step (applied by code after the model's answer):** "
        f"raw model probability {raw:.1%} -> submitted {adjusted:.1%}. "
        "LLM forecasters share a documented bias towards 'Yes' and towards 50%, "
        "so the bot applies p' = sigmoid("
        f"{slope:g} * logit(p) {'+' if shift >= 0 else '-'} {abs(shift):g})."
    )


BASE_RATE_NOTE = (
    "Calibration reminder: most forecasting-tournament questions resolve No "
    "(about 60% historically), and language-model forecasters tend to "
    "overestimate Yes and hedge towards 50%. Anchor on the base rate and the "
    "status quo, and only move far from it with specific evidence."
)
