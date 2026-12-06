import numpy as np

from src.models.laboratory_update import update_scores


def test_neutral_or_disabled_evidence_retains_the_original_scores():
    primary = np.array([[0.7, 0.3]])
    np.testing.assert_array_equal(update_scores(primary, np.zeros_like(primary), 0.5), primary)
    np.testing.assert_array_equal(update_scores(primary, np.ones_like(primary), 0), primary)


def test_labs_can_strengthen_or_weaken_the_same_primary_prediction():
    primary = np.array([[0.65, 0.35], [0.65, 0.35]])
    evidence = np.array([[1.0, -1.0], [-1.0, 1.0]])
    updated = update_scores(primary, evidence, 0.5)
    assert updated[0, 0] > primary[0, 0]
    assert updated[1, 0] < primary[1, 0]
    np.testing.assert_allclose(updated.sum(axis=1), 1.0)
