from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import numpy as np

app = FastAPI(title="MBA Mental Health Early Warning API")


class SessionFeatures(BaseModel):
    # milliseconds per key
    avg_keystroke_ms: float
    keystroke_variability: float
    # minutes of nighttime scrolling (e.g. 22:00–06:00)
    nightly_scrolling_min: float
    # unlock counts
    total_unlocks: int
    night_unlocks: int


class RiskResult(BaseModel):
    risk_score: float
    risk_level: str
    summary: str
    contributing_factors: List[str]


class BaselineWindow(BaseModel):
    # Simple rolling baseline stats from the device
    avg_keystroke_ms_mean: float
    avg_keystroke_ms_std: float
    nightly_scrolling_mean: float
    nightly_scrolling_std: float
    night_unlocks_mean: float
    night_unlocks_std: float


class EvaluateRequest(BaseModel):
    session: SessionFeatures
    baseline: Optional[BaselineWindow] = None


@app.get("/health")
def health():
    return {"status": "ok", "service": "mba-risk-engine"}


@app.post("/evaluate", response_model=RiskResult)
def evaluate(req: EvaluateRequest):
    """
    Simple anomaly-style scoring that compares the current
    session to a rolling baseline if provided. This is not
    a clinical model, but is good enough for a realistic demo.
    """
    s = req.session

    z_scores = []
    factors = []

    if req.baseline:
        b = req.baseline

        def z(current, mean, std, label):
            if std <= 1e-6:
                return 0.0
            z_val = (current - mean) / std
            if abs(z_val) >= 1.5:
                direction = "higher" if z_val > 0 else "lower"
                factors.append(f"{label} is significantly {direction} than usual")
            return z_val

        z_scores.append(z(s.avg_keystroke_ms, b.avg_keystroke_ms_mean, b.avg_keystroke_ms_std, "Typing speed"))
        z_scores.append(z(s.nightly_scrolling_min, b.nightly_scrolling_mean, b.nightly_scrolling_std, "Nighttime scrolling"))
        z_scores.append(z(float(s.night_unlocks), b.night_unlocks_mean, b.night_unlocks_std, "Night unlocks"))

    # Fallback heuristic features even without baseline
    heuristic = 0.0
    if s.avg_keystroke_ms > 260:
        heuristic += 0.25
        factors.append("Typing is slower than typical healthy range")
    if s.nightly_scrolling_min > 45:
        heuristic += 0.3
        factors.append("Nighttime scrolling is prolonged")
    if s.night_unlocks > 8:
        heuristic += 0.3
        factors.append("Frequent night unlocks suggest fragmented sleep")

    if z_scores:
        z_norm = float(min(5.0, np.sqrt(np.mean(np.square(z_scores)))) / 5.0)
    else:
        z_norm = 0.0

    risk_score = float(min(1.0, 0.6 * z_norm + heuristic))

    if risk_score < 0.33:
        level = "low"
        summary = "Digital rhythms look stable. No clear early-warning signals detected."
    elif risk_score < 0.66:
        level = "moderate"
        summary = "Some micro-rhythmic changes detected. Consider monitoring and light self-care."
    else:
        level = "high"
        summary = "Sustained deviations in digital rhythms. Consider reaching out to a professional or trusted person."

    if not factors:
        factors.append("Patterns within typical range of the configured baselines")

    return RiskResult(
        risk_score=round(risk_score, 2),
        risk_level=level,
        summary=summary,
        contributing_factors=factors,
    )


# For local dev: `uvicorn backend.app:app --reload`


