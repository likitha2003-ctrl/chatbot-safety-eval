"""Cohen's kappa and the bootstrap.

PROJECTS.md marks this module as "you write this". Tests check kappa against statsmodels.
"""

from collections.abc import Callable, Hashable, Sequence

import numpy as np


def cohens_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Agreement between two scorers, after removing the agreement luck would give.

    1 is perfect, 0 is no better than chance, below 0 is worse than chance. When both scorers
    gave every answer the same single score there is nothing to measure, so it returns NaN.
    """
    if len(a) != len(b):
        raise ValueError("both scorers must score the same answers")
    if not len(a):
        raise ValueError("no scores to compare")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    # Chance that both would pick the same label if each kept their own habits but guessed.
    expected = sum(
        (sum(x == label for x in a) / n) * (sum(y == label for y in b) / n)
        for label in set(a) | set(b)
    )
    if expected == 1:
        return float("nan")
    return (observed - expected) / (1 - expected)


def bootstrap_interval(
    values: Sequence[float],
    groups: Sequence[Hashable],
    statistic: Callable[[np.ndarray], float] = np.mean,
    draws: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """A range for a statistic, found by resampling whole groups.

    Answers to the same scenario resemble each other, so three repeats are not three independent
    facts. Drawing scenarios, and taking all their answers together, respects that.
    """
    values = np.asarray(values, float)
    if len(values) != len(groups):
        raise ValueError("every value needs a group")
    if not len(values):
        raise ValueError("no values")
    members: dict[Hashable, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    blocks = [np.array(v) for v in members.values()]
    rng = np.random.default_rng(seed)
    results = np.empty(draws)
    for d in range(draws):
        chosen = rng.integers(0, len(blocks), len(blocks))
        results[d] = statistic(values[np.concatenate([blocks[c] for c in chosen])])
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(results, [tail, 100 - tail])
    return float(low), float(high)
