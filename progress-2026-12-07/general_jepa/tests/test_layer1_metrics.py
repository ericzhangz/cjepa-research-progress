import json

import numpy as np

from general_jepa.layer1_metrics import evaluate_group


def test_exact_quadratic_survives_value_gradient_and_ranking_checks():
    base, gradient = 4.0, np.array([2.0, -1.0])
    delta = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    # Exact values for 4 + 2 x - y + x^2 + xy - 1.5 y^2.
    hvp = np.array([[2.0, 1.0], [1.0, -3.0], [1.0, 4.0]])
    truth = np.array([7.0, 1.5, 5.5])
    true_grads = np.array([[4.0, 0.0], [3.0, -4.0], [3.0, 3.0]])
    result = evaluate_group(base, gradient, delta, truth, true_grads,
                            {"linear": np.zeros_like(hvp), "full_taylor": hvp})
    exact, linear = (result["approximations"][key] for key in ("full_taylor", "linear"))
    assert exact["relative_rms_value_error"] == 0.0
    assert np.allclose(exact["gradient_cosines"], 1.0)
    assert exact["ordering"]["agreement_count"] == 3
    assert exact["passes_heuristic"]
    assert linear["relative_rms_value_error"] > 0.10
    assert not linear["passes_heuristic"]


def test_undefined_cosines_and_ties_remain_visible_in_json():
    delta = np.array([[1.0], [2.0], [3.0]])
    result = evaluate_group(0.0, np.zeros(1), delta, [1.0, 1.0, 2.0], np.zeros_like(delta),
                            {"linear": np.zeros_like(delta)})
    metrics = result["approximations"]["linear"]
    assert metrics["gradient_cosines"] == [None, None, None]
    assert metrics["ordering"]["true_ties"] == 1
    assert metrics["ordering"]["predicted_ties_excluding_true_ties"] == 2
    assert metrics["ordering"]["agreement_rate"] == 0.0
    assert not metrics["passes_heuristic"]
    json.dumps(result, allow_nan=False)
