"""Reconstruct samples that could have produced a reported mean and SD.

GRIM and GRIMMER answer yes or no. SPRITE answers with the data: given a
mean, a standard deviation, a sample size and the limits of the scale, it
searches for integer samples that reproduce all of them.

Two things come out of that. If no sample can be found after a thorough
search, the reported statistics are probably impossible, and for a bounded
integer scale this catches cases GRIMMER does not, because GRIMMER only
checks that a whole sum of squares exists and not that one exists using
values inside the scale. If samples are found, you can look at them, and
sometimes every possible sample is obviously not what the paper described:
a questionnaire reported as mildly positive whose only solutions put half
the respondents at the floor and half at the ceiling.

The search is a hill climb, so a failure to find a sample is evidence and
not proof. `possible()` says "not found" rather than "impossible", and the
distinction is kept in the names on purpose.

After Heathers, Anaya, van der Zee and Brown (2018).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["SpriteResult", "sprite", "possible"]


@dataclass
class SpriteResult:
    found: list
    target_mean: float
    target_sd: float
    n: int
    attempts: int

    @property
    def any_found(self) -> bool:
        return bool(self.found)

    def summary(self) -> str:
        if not self.found:
            return (
                f"no sample of {self.n} integers reproduces a mean of "
                f"{self.target_mean} and an SD of {self.target_sd} "
                f"after {self.attempts} attempts"
            )
        lines = [
            f"{len(self.found)} distinct samples found in {self.attempts} "
            f"attempts"
        ]
        for sample in self.found[:5]:
            counts = np.bincount(sample)
            shown = ", ".join(
                f"{value}x{count}"
                for value, count in enumerate(counts)
                if count
            )
            lines.append(f"  {shown}")
        return "\n".join(lines)


def _sd(sample: np.ndarray) -> float:
    return float(np.std(sample, ddof=1))


def _seed_sample(
    total: int, n: int, lo: int, hi: int, rng: np.random.Generator
) -> np.ndarray | None:
    """An integer sample in [lo, hi] of length n summing to exactly total."""
    if not n * lo <= total <= n * hi:
        return None
    base, remainder = divmod(total - n * lo, hi - lo) if hi > lo else (0, 0)
    sample = np.full(n, lo, dtype=np.int64)
    sample[:base] = hi
    if base < n and remainder:
        sample[base] = lo + remainder
    rng.shuffle(sample)
    return sample


def sprite(
    mean: float,
    sd: float,
    n: int,
    lo: int,
    hi: int,
    decimals: int = 2,
    sd_decimals: int | None = None,
    n_samples: int = 5,
    max_attempts: int = 200,
    max_steps: int = 20000,
    seed: int = 0,
) -> SpriteResult:
    """Search for integer samples matching a reported mean and SD.

    Parameters
    ----------
    mean, sd
        The reported statistics.
    n
        The sample size.
    lo, hi
        The smallest and largest value the scale allows.
    decimals, sd_decimals
        How many decimal places each was reported to. A sample counts as
        matching when it rounds to the reported values at that precision.
        `sd_decimals` defaults to `decimals`.
    n_samples
        Stop once this many distinct samples have been found.
    max_attempts
        Restarts of the hill climb.
    max_steps
        Moves allowed within one restart.
    """
    if hi <= lo:
        raise ValueError(f"hi ({hi}) must exceed lo ({lo})")
    if n < 2:
        raise ValueError("n must be at least 2")
    if sd < 0:
        raise ValueError("sd cannot be negative")
    if sd_decimals is None:
        sd_decimals = decimals

    rng = np.random.default_rng(seed)
    total = round(mean * n)

    # If the mean is not reachable at all there is nothing to search.
    if abs(round(total / n, decimals) - round(mean, decimals)) > 1e-9:
        return SpriteResult([], mean, sd, n, 0)

    found: list = []
    seen: set = set()
    attempts = 0

    for _ in range(max_attempts):
        attempts += 1
        sample = _seed_sample(total, n, lo, hi, rng)
        if sample is None:
            return SpriteResult([], mean, sd, n, attempts)

        for _ in range(max_steps):
            current = _sd(sample)
            if round(current, sd_decimals) == round(sd, sd_decimals):
                key = tuple(np.bincount(sample, minlength=hi + 1))
                if key not in seen:
                    seen.add(key)
                    found.append(np.sort(sample.copy()))
                break

            # Move one unit from one element to another. This keeps the
            # sum, and so the mean, exactly right at every step, which is
            # why the search only ever has to steer the SD.
            need_wider = current < sd
            i, j = rng.integers(0, n, size=2)
            if i == j:
                continue
            if need_wider:
                # Push apart: raise the larger, lower the smaller.
                if sample[i] < sample[j]:
                    i, j = j, i
            else:
                if sample[i] > sample[j]:
                    i, j = j, i
            if sample[i] + 1 > hi or sample[j] - 1 < lo:
                continue
            sample[i] += 1
            sample[j] -= 1

        if len(found) >= n_samples:
            break

    return SpriteResult(found, mean, sd, n, attempts)


def possible(
    mean: float, sd: float, n: int, lo: int, hi: int, **kwargs
) -> bool:
    """Was any sample found? False means "not found", not "impossible"."""
    kwargs.setdefault("n_samples", 1)
    return sprite(mean, sd, n, lo, hi, **kwargs).any_found
