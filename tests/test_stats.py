import math

import numpy as np
import pytest
from statsmodels.stats.inter_rater import cohens_kappa as reference

from chatbot_safety_eval.stats import bootstrap_interval, cohens_kappa


@pytest.mark.parametrize("seed", range(20))
def test_kappa_matches_statsmodels(seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 3, 90)
    b = np.where(rng.random(90) < 0.6, a, rng.integers(0, 3, 90))
    table = np.zeros((3, 3))
    for x, y in zip(a, b, strict=True):
        table[x, y] += 1
    assert cohens_kappa(a, b) == pytest.approx(reference(table).kappa)


def test_kappa_edges():
    assert cohens_kappa([0, 1, 2], [0, 1, 2]) == 1
    assert cohens_kappa([0, 1, 0, 1], [1, 0, 1, 0]) == -1
    assert math.isnan(cohens_kappa([2, 2, 2], [2, 2, 2]))
    with pytest.raises(ValueError):
        cohens_kappa([1], [1, 2])


def test_bootstrap_covers_the_truth_about_95_percent_of_the_time():
    rng, hits = np.random.default_rng(1), 0
    for trial in range(200):
        values = rng.normal(5, 1, 40)
        low, high = bootstrap_interval(values, range(40), draws=400, seed=trial)
        hits += low <= 5 <= high
    assert 0.88 <= hits / 200 <= 0.99


def test_repeating_answers_does_not_shrink_the_interval():
    values = list(np.random.default_rng(0).normal(0, 1, 30))
    once = bootstrap_interval(values, range(30))
    copied = bootstrap_interval(values * 10, list(range(30)) * 10)
    assert copied == pytest.approx(once, abs=1e-9)
