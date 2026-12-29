import numpy as np
import pandas as pd
import pytest

from monitor import check_drift, fit_limits, psi


def frame(rng, n, shift=0.0):
    p = np.clip(rng.beta(.5, .5, n) + shift, 0, 1)
    return pd.DataFrame({"probability": p, "n_words": rng.integers(1, 40, n), "label": (p >= .5).astype(int)})


def test_psi_same_data_is_zero():
    x = np.random.default_rng(0).normal(size=1000)
    assert psi(x, x) == 0


def test_psi_matches_module_exercise_c6():
    """Soal C6: proporsi [0,5; 0,3; 0,2] menjadi [0,3; 0,3; 0,4] memberi PSI 0,241."""
    ref = np.repeat([1, 2, 3], [50, 30, 20]) + np.linspace(0, .5, 100)
    e, a = np.array([.5, .3, .2]), np.array([.3, .3, .4])
    assert float(np.sum((a - e) * np.log(a / e))) == pytest.approx(0.241, abs=.001)
    cuts_new = np.concatenate([np.tile(ref[:50], 6), np.tile(ref[50:80], 10), np.tile(ref[80:], 20)])
    assert psi(ref, cuts_new) == pytest.approx(0.241, abs=.01)


def test_drift_detected_and_quiet_without_drift():
    rng = np.random.default_rng(1)
    ref = frame(rng, 4000)
    limits = fit_limits(ref, n=300)
    quiet = [bool(check_drift(ref, frame(rng, 500), limits)) for _ in range(50)]
    assert np.mean(quiet) < 0.2
    assert "psi_skor" in check_drift(ref, frame(rng, 500, shift=.3), limits)
