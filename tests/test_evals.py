import json
from pathlib import Path

from evals.calibration import calibration_report
from evals.runner import check_gate, paired_bootstrap, run_evals, wilson


def test_eval_gate_passes(settings, service):
    run = run_evals(settings=settings, service=service)
    gate = json.loads(Path("evals/gate.json").read_text())
    ok, failures = check_gate(run["summary"], gate)
    assert run["summary"]["leakage_cases"] == 0
    assert ok, failures


def test_wilson_and_bootstrap():
    lo, hi = wilson(2, 6)
    assert lo < 0.33 < hi
    rows_a = [{"id": str(i), "passed": i % 2 == 0} for i in range(20)]
    rows_b = [{"id": str(i), "passed": True} for i in range(20)]
    result = paired_bootstrap(rows_a, rows_b)
    assert result["delta"] == 0.5 and result["ci_95"][0] > 0


def test_calibration_kappa():
    report = calibration_report([1, 1, 0, 0, 1], [1, 0, 0, 0, 1])
    assert report["agreement"] == 0.8 and report["cohens_kappa"] > 0.5
