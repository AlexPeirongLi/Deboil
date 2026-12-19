"""Paired significance test for comparing two systems on the same questions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy


@dataclass(frozen=True)
class PairedResult:
    """System minus baseline, averaged over questions."""

    mean_difference: float
    ci_low: float
    ci_high: float
    p_value: float
    wins: int
    losses: int
    ties: int


def paired_test(
    baseline: Sequence[float],
    system: Sequence[float],
    iterations: int = 20_000,
    seed: int = 0,
) -> PairedResult:
    """Two-sided paired randomisation (sign-flip) test, with a bootstrap 95% interval.

    The p-value counts how often randomly flipping the sign of each question's
    difference gives a mean at least as far from zero as the observed one.
    """
    if len(baseline) != len(system):
        raise ValueError(f"{len(baseline)} baseline scores for {len(system)} system scores")
    if not baseline:
        raise ValueError("no questions to compare")
    generator = numpy.random.default_rng(seed)
    difference = numpy.asarray(system, dtype=float) - numpy.asarray(baseline, dtype=float)
    observed = float(difference.mean())
    signs = generator.choice([-1.0, 1.0], size=(iterations, difference.size))
    null = (signs * difference).mean(axis=1)
    extreme = int(numpy.sum(numpy.abs(null) >= abs(observed) - 1e-12))
    p_value = (extreme + 1) / (iterations + 1)
    samples = generator.integers(0, difference.size, size=(iterations, difference.size))
    low, high = numpy.percentile(difference[samples].mean(axis=1), [2.5, 97.5])
    return PairedResult(
        mean_difference=observed,
        ci_low=float(low),
        ci_high=float(high),
        p_value=float(p_value),
        wins=int((difference > 0).sum()),
        losses=int((difference < 0).sum()),
        ties=int((difference == 0).sum()),
    )
