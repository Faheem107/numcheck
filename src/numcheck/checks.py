"""Consistency checks for reported summary statistics.

Each function answers one question of the form "could these numbers have
come from any real dataset at all". None of them can show that a result is
wrong. They show that a set of numbers, as printed, cannot all be true
together, which means at least one of them was mistyped, miscopied,
rounded oddly, or computed from a different sample than the one stated.

The checks differ a lot in how much they assume, and that is the thing to
keep track of when reading the results:

===============  ======================================================
Check            What it needs you to believe
===============  ======================================================
`sd_bound`       The data lie between a known lower and upper limit.
                 Nothing else. This is a mathematical identity.
`mean_bound`     The same.
`grim`           Every raw value was a whole number.
`grimmer`        The same, plus a known divisor for the variance.
===============  ======================================================

`sd_bound` is the strongest of these in the sense that matters: it rests on
an inequality that holds for every bounded distribution, so a failure is
not a judgement call. GRIM is more famous but needs the integer assumption,
and that assumption is wrong often enough that a GRIM failure on data you
do not control is a question rather than a verdict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

__all__ = [
    "CheckResult",
    "grim",
    "grimmer",
    "sd_bound",
    "mean_bound",
    "interval_contains_mean",
    "max_sd",
    "decimal_places",
]


@dataclass
class CheckResult:
    """The outcome of one check on one reported statistic."""

    check: str
    passed: bool
    reason: str = ""
    detail: Optional[dict] = None

    def __bool__(self) -> bool:
        return self.passed


def decimal_places(text: str) -> int:
    """Decimal places as written.

    Takes a string, not a float, and that is deliberate. "0.50" and "0.5"
    parse to the same number but make different claims about precision, and
    GRIM depends entirely on which one was printed.
    """
    text = str(text).strip()
    if "e" in text.lower():
        raise ValueError(
            f"cannot count decimal places in scientific notation: {text!r}"
        )
    if "." not in text:
        return 0
    return len(text.rsplit(".", 1)[1])


def grim(
    mean: float,
    n: int,
    decimals: int,
    items: int = 1,
    tolerance: float = 1e-9,
) -> CheckResult:
    """Granularity-related inconsistency of means.

    If every observation is a whole number, the sum is a whole number, so
    the mean must be a whole number divided by n. Only a few values are
    possible at any given number of decimal places, and a reported mean
    that is not one of them cannot be right.

    Parameters
    ----------
    mean
        The reported mean.
    n
        The sample size it was computed from.
    decimals
        How many decimal places the mean was reported to. Count them from
        the printed string, with `decimal_places`.
    items
        For a scale that averages several integer items per person, the
        number of items. A 10 item scale scored 1 to 5 has a granularity of
        1/10 per person, so the effective divisor is n * items.
    tolerance
        Slack for floating point. Not a fudge factor for near misses.

    Notes
    -----
    GRIM says nothing when n is large relative to the precision. With a
    mean to 2 decimal places, every value is reachable once n reaches 100,
    so the check cannot fail and reporting a pass is meaningless. The result
    carries `informative` in its detail so you can exclude those rather than
    count them as passes.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if items <= 0:
        raise ValueError(f"items must be positive, got {items}")
    if decimals < 0:
        raise ValueError(f"decimals cannot be negative, got {decimals}")

    granularity = 1.0 / (n * items)
    informative = granularity > 10 ** (-decimals)

    total = mean * n * items
    nearest = round(total)
    reconstructed = nearest / (n * items)
    # Compare at the reported precision, since that is all the mean claims.
    rounded = round(reconstructed, decimals)
    consistent = abs(rounded - mean) <= tolerance

    return CheckResult(
        check="grim",
        passed=consistent,
        reason=""
        if consistent
        else (
            f"a mean of {mean} to {decimals} dp is not reachable from "
            f"{n} whole numbers; the nearest reachable value is "
            f"{rounded:.{decimals}f}"
        ),
        detail={
            "n": n,
            "items": items,
            "granularity": granularity,
            "informative": informative,
            "nearest_possible": rounded,
            "implied_sum": nearest,
        },
    )


def grimmer(
    mean: float,
    sd: float,
    n: int,
    mean_decimals: int,
    sd_decimals: int,
    tolerance: float = 1e-9,
) -> CheckResult:
    """Granularity-related inconsistency of means, extended to the SD.

    With integer data the sum of squares is also an integer, so only
    certain standard deviations are possible for a given mean and n. This
    implements the reachability part: it reconstructs the integer sum from
    the mean, works out which integer sums of squares are compatible with
    the reported SD once rounding is allowed, and checks that at least one
    exists and has the right parity.

    This is a weaker version of the published GRIMMER test. It will catch a
    standard deviation that is arithmetically unreachable, and it will not
    catch every one that is unreachable for subtler reasons. A pass here is
    not a clean bill of health.
    """
    if sd < 0:
        return CheckResult(
            "grimmer", False, f"a standard deviation cannot be negative: {sd}"
        )
    base = grim(mean, n, mean_decimals, tolerance=tolerance)
    if not base.passed:
        return CheckResult(
            "grimmer", False, "the mean itself fails GRIM", base.detail
        )
    if n < 2:
        raise ValueError("a standard deviation needs at least 2 observations")

    total = round(mean * n)
    half = 0.5 * 10 ** (-sd_decimals)
    lo_sd = max(sd - half, 0.0)
    hi_sd = sd + half

    # sum of squares implied by a given sample standard deviation
    def sum_sq(value: float) -> float:
        return value ** 2 * (n - 1) + total ** 2 / n

    lo = sum_sq(lo_sd)
    hi = sum_sq(hi_sd)

    first = math.ceil(lo - tolerance)
    last = math.floor(hi + tolerance)
    if last < first:
        return CheckResult(
            "grimmer",
            False,
            f"no whole sum of squares lies between {lo:.4f} and {hi:.4f}, "
            f"so an SD of {sd} is not reachable with n = {n}",
            {"sum": total, "lo": lo, "hi": hi},
        )

    # The sum and the sum of squares of integers always have the same parity.
    parities = [s for s in range(first, last + 1) if (s - total) % 2 == 0]
    if not parities:
        return CheckResult(
            "grimmer",
            False,
            f"every whole sum of squares in range has the wrong parity for a "
            f"sum of {total}",
            {"sum": total, "candidates": list(range(first, last + 1))},
        )

    return CheckResult(
        "grimmer", True, "", {"sum": total, "n_candidates": len(parities)}
    )


def max_sd(mean: float, lower: float, upper: float, n: Optional[int] = None) -> float:
    """Largest standard deviation possible for a bounded variable.

    For any distribution on [lower, upper] with the given mean, the
    population variance cannot exceed (mean - lower) * (upper - mean). The
    extreme case is all the mass piled at the two ends.

    When `n` is given the bound is scaled by n / (n - 1), because a sample
    standard deviation divides by n - 1 and can therefore sit slightly
    above the population bound.
    """
    if upper <= lower:
        raise ValueError(f"upper ({upper}) must exceed lower ({lower})")
    if not lower <= mean <= upper:
        return 0.0
    variance = (mean - lower) * (upper - mean)
    if n is not None:
        if n < 2:
            raise ValueError("n must be at least 2")
        variance *= n / (n - 1)
    return math.sqrt(max(variance, 0.0))


def sd_bound(
    mean: float,
    sd: float,
    lower: float,
    upper: float,
    n: Optional[int] = None,
    tolerance: float = 1e-9,
) -> CheckResult:
    """Is the reported standard deviation possible for a bounded measure?

    This is the check to reach for first when a measure has known limits,
    such as a percentage or a scale with a floor and a ceiling. It assumes
    only that the data lie within those limits. No integers, no
    distributional shape, no independence.
    """
    if sd < 0:
        return CheckResult(
            "sd_bound", False, f"a standard deviation cannot be negative: {sd}"
        )
    limit = max_sd(mean, lower, upper, n)
    if sd <= limit + tolerance:
        return CheckResult(
            "sd_bound", True, "", {"max_possible": limit, "ratio": sd / limit if limit else float("inf")}
        )
    return CheckResult(
        "sd_bound",
        False,
        f"an SD of {sd} is impossible for a mean of {mean} on [{lower}, "
        f"{upper}]; the largest possible is {limit:.4f}",
        {"max_possible": limit, "ratio": sd / limit if limit else float("inf")},
    )


def mean_bound(
    mean: float, lower: float, upper: float, tolerance: float = 1e-9
) -> CheckResult:
    """Does the reported mean lie inside the limits of the measure?"""
    if lower - tolerance <= mean <= upper + tolerance:
        return CheckResult("mean_bound", True)
    return CheckResult(
        "mean_bound",
        False,
        f"a mean of {mean} lies outside the range [{lower}, {upper}]",
        {"lower": lower, "upper": upper},
    )


def interval_contains_mean(
    mean: float, lower: float, upper: float, tolerance: float = 1e-9
) -> CheckResult:
    """Does a reported interval actually contain the estimate it is for?

    A confidence interval, an interquartile range and an observed minimum
    and maximum all have to contain the mean they are reported beside. A
    confidence interval for a mean is centred on it; a full range and an
    interquartile range contain it by construction.

    This assumes nothing at all, not even that the measure is bounded, so a
    failure means one of the three numbers is simply not what it is
    labelled as. It is the cheapest check here and in practice it catches
    the most ordinary mistake there is: two numbers swapped, or an interval
    copied from the row above.
    """
    if upper < lower - tolerance:
        return CheckResult(
            "interval",
            False,
            f"the interval is inverted: lower {lower} exceeds upper {upper}",
            {"lower": lower, "upper": upper},
        )
    if lower - tolerance <= mean <= upper + tolerance:
        return CheckResult("interval", True, "", {"width": upper - lower})
    return CheckResult(
        "interval",
        False,
        f"a mean of {mean} lies outside its own reported interval "
        f"[{lower}, {upper}]",
        {"lower": lower, "upper": upper, "width": upper - lower},
    )
