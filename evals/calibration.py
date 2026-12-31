"""LLM-judge calibration vs human labels: agreement + Cohen's kappa.
Judge model/prompt must be pinned; recalibrate on any change."""
from __future__ import annotations


def cohens_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    agree = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    labels = set(a) | set(b)
    expected = sum((a.count(label) / n) * (b.count(label) / n) for label in labels)
    return round((agree - expected) / (1 - expected), 4) if expected < 1 else 1.0


def calibration_report(human: list, judge: list) -> dict:
    n = len(human)
    return {"n": n,
            "agreement": round(sum(1 for x, y in zip(human, judge, strict=True)
                                   if x == y) / n, 4) if n else 0.0,
            "cohens_kappa": cohens_kappa(human, judge),
            "false_pass_rate": round(
                sum(1 for h, j in zip(human, judge, strict=True) if not h and j)
                / max(1, sum(1 for h in human if not h)), 4)}
