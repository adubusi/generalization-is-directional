"""Utilities for constructing diversity-controlled support-exclusion designs."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TrainingAllocation:
    total_samples: int
    distinct_conditions: int
    samples_per_condition: int


def balanced_allocation(total_samples: int, distinct_conditions: int) -> TrainingAllocation:
    """Return a balanced allocation and reject silently unbalanced designs."""
    if total_samples <= 0 or distinct_conditions <= 0:
        raise ValueError("sample and condition counts must be positive")
    if total_samples % distinct_conditions:
        raise ValueError("total_samples must be divisible by distinct_conditions")
    return TrainingAllocation(
        total_samples=total_samples,
        distinct_conditions=distinct_conditions,
        samples_per_condition=total_samples // distinct_conditions,
    )


def interval_support_distance(value: float, lower: float, upper: float) -> float:
    """Distance outside [lower, upper], normalized by the training interval width."""
    if not lower < upper:
        raise ValueError("training support must have positive width")
    width = upper - lower
    if value < lower:
        return (lower - value) / width
    if value > upper:
        return (value - upper) / width
    return 0.0


def resolution_support_distance(test_resolution: int, train_resolution: int) -> float:
    """Absolute octave distance between test and training resolutions."""
    if test_resolution <= 0 or train_resolution <= 0:
        raise ValueError("resolutions must be positive")
    return abs(math.log2(test_resolution / train_resolution))

