"""Measure local Taylor approximations to the frozen LeWM probe function."""

import numpy as np


def _ordering(truth, prediction):
    """Exclude exact true ties. A predicted tie on an eligible pair is not concordant."""
    left, right = np.triu_indices(len(truth), k=1)
    true_sign = np.sign(truth[left] - truth[right])
    predicted_sign = np.sign(prediction[left] - prediction[right])
    eligible = true_sign != 0
    count = int(eligible.sum())
    agreement = int((eligible & (true_sign == predicted_sign)).sum())
    return {
        "pairs": len(left),
        "true_ties": int((~eligible).sum()),
        "predicted_ties_excluding_true_ties": int((eligible & (predicted_sign == 0)).sum()),
        "eligible": count,
        "agreement_count": agreement,
        "reversal_count": int((eligible & (true_sign == -predicted_sign)).sum()),
        "agreement_rate": agreement / count if count else None,
    }


def evaluate_group(base_value, base_grad, displacements, true_values, true_grads, approx_hvp):
    """Compare Taylor values and gradients at a group of same-root probes.

    Each candidate HVP array contains H @ delta for the rows of displacements.
    Normalization uses the RMS true value change from the root, not the absolute
    root cost. A zero denominator makes relative error undefined. Cosines for
    zero-norm gradients are undefined and excluded from the median. The pass
    flag is a descriptive threshold for the evaluated probe group only.
    """
    base_grad = np.asarray(base_grad, dtype=np.float64)
    displacements = np.asarray(displacements, dtype=np.float64)
    true_values = np.asarray(true_values, dtype=np.float64)
    true_grads = np.asarray(true_grads, dtype=np.float64)
    if (displacements.ndim != 2 or not len(displacements)
            or base_grad.shape != displacements.shape[1:]
            or true_values.shape != displacements.shape[:1]
            or true_grads.shape != displacements.shape):
        raise ValueError("expected nonempty [N,D] probes, [D] root gradient, [N] values and [N,D] gradients")
    if not all(np.isfinite(x).all() for x in (base_value, base_grad, displacements, true_values, true_grads)):
        raise ValueError("probe inputs must be finite")

    true_change = true_values - base_value
    rms_true_change = float(np.sqrt(np.mean(true_change ** 2)))
    true_grad_norm = np.linalg.norm(true_grads, axis=1)
    linear_change = np.einsum("nd,d->n", displacements, base_grad)
    approximations = {}
    for name, hvp in approx_hvp.items():
        hvp = np.asarray(hvp, dtype=np.float64)
        if hvp.shape != displacements.shape or not np.isfinite(hvp).all():
            raise ValueError(f"{name} HVP must be finite and have probe shape")
        quadratic_change = 0.5 * np.einsum("nd,nd->n", displacements, hvp)
        predicted_values = base_value + linear_change + quadratic_change
        predicted_grads = base_grad + hvp
        abs_errors = np.abs(predicted_values - true_values)
        rms_error = float(np.sqrt(np.mean(abs_errors ** 2)))
        relative_error = rms_error / rms_true_change if rms_true_change > 0 else None

        denominators = np.linalg.norm(predicted_grads, axis=1) * true_grad_norm
        valid = denominators > 0
        cosines = np.einsum("nd,nd->n", predicted_grads[valid], true_grads[valid]) / denominators[valid]
        cosines = np.clip(cosines, -1.0, 1.0)
        cosine_by_probe = [None] * len(true_values)
        for i, cosine in zip(np.flatnonzero(valid), cosines):
            cosine_by_probe[i] = float(cosine)
        median_cosine = float(np.median(cosines)) if len(cosines) else None
        ordering = _ordering(true_values, predicted_values)
        agreement = ordering["agreement_rate"]
        approximations[name] = {
            "predicted_values": predicted_values.tolist(),
            "absolute_value_errors": abs_errors.tolist(),
            "rms_value_error": rms_error,
            "relative_rms_value_error": relative_error,
            "gradient_cosines": cosine_by_probe,
            "valid_gradient_cosines": int(valid.sum()),
            "median_gradient_cosine": median_cosine,
            "ordering": ordering,
            "passes_heuristic": (relative_error is not None and relative_error <= 0.10
                                 and median_cosine is not None and median_cosine >= 0.95
                                 and agreement is not None and agreement >= 0.90),
        }
    return {"n_probes": len(true_values), "rms_true_change": rms_true_change,
            "approximations": approximations}
