import numpy as np
from properscoring import crps_ensemble

from src.evaluation.metrics import crps_ensemble_chunked, interval_coverage, mae, rmse, smape


def test_error_metrics_match_hand_calculation():
    observed = np.array([1.0, 2.0, 4.0])
    predicted = np.array([1.0, 3.0, 2.0])

    assert mae(observed, predicted) == 1.0
    assert np.isclose(rmse(observed, predicted), np.sqrt(5.0 / 3.0))
    assert np.isclose(smape(observed, predicted), 100.0 * (0.0 + 0.4 + 2.0 / 3.0) / 3.0)


def test_interval_coverage_and_crps_use_project_implementations():
    observed = np.array([1.0, 2.0, 4.0])
    lower = np.array([0.5, 1.0, 4.5])
    upper = np.array([1.5, 3.0, 5.0])

    assert interval_coverage(observed, lower, upper) == 2.0 / 3.0

    ensemble = np.array(
        [
            [0.5, 1.0, 1.5],
            [1.0, 2.0, 3.0],
            [3.0, 4.0, 5.0],
        ]
    )
    assert np.allclose(
        crps_ensemble_chunked(observed, ensemble, chunk_size=2),
        crps_ensemble(observed, ensemble),
    )
