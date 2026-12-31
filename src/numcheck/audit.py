"""Run the checks over a table of reported statistics.

The point of doing this in bulk rather than one statistic at a time is that
a single inconsistency tells you almost nothing. Typos happen. What is
informative is the rate: how often a corpus of reported numbers fails a
check that no correct number can fail, and whether that rate is higher in
some kinds of reporting than others.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from .checks import (
    CheckResult,
    grim,
    grimmer,
    interval_contains_mean,
    mean_bound,
    sd_bound,
)

__all__ = ["Record", "AuditReport", "audit", "infer_bounds", "terminal_digits"]


# Units whose natural limits are known without being told. The percentage
# patterns are the useful ones: a percentage is bounded at 0 and 100 by
# definition, which makes the variance bound apply with no further
# assumption about what was measured.
_PERCENT = re.compile(
    r"\b(percent|percentage|pct|%)\b|\bpercent(age)?\s+of\b", re.I
)
_PROPORTION = re.compile(r"\bproportion\b|\bfraction\b", re.I)


def infer_bounds(unit: str, context: str = "") -> Optional[tuple]:
    """Guess the limits of a measure from how it is described.

    Returns `(lower, upper)` or None. Only returns limits it is confident
    about, which in practice means percentages. Being wrong here would
    manufacture false failures out of nothing, so the rule is deliberately
    narrow: the unit has to say percent, and nothing about the measure may
    suggest a change, since a change in a percentage can go negative and
    is not bounded by the percentage's own limits.

    `context` is the title of the measure, and passing it is not optional
    in practice. A unit of "Percentage of blood pumped from LV" is a plain
    percentage; the same unit under a title beginning "Change from
    Baseline in" is a difference that may be negative. The word that
    settles it is in the title, so a rule that reads only the unit marks
    every such measure as an error. That mistake accounted for most of
    what this check first reported.
    """
    if not unit:
        return None
    text = unit.strip().lower()
    haystack = f"{text} {context.strip().lower()}"
    if re.search(r"\bchange\b|\bchanges\b|\bdifference\b|\bincrease\b|"
                 r"\bdecrease\b|\breduction\b|\breduced\b|\bimprovement\b|"
                 r"\bdelta\b|\bshift\b|\bfrom baseline\b|\bversus\b|"
                 r"\bminus\b|\brelative to\b|\bcompared (to|with)\b|"
                 r"\bpoint", haystack):
        return None
    # A unit that multiplies a percentage by something else, such as an
    # area under the curve in "percent x h", is no longer a percentage and
    # is not bounded by 0 and 100.
    if re.search(r"[x*]\s*(h|hr|hour|min|day)\b|\bauc\b", haystack):
        return None
    if _PERCENT.search(text):
        return (0.0, 100.0)
    if _PROPORTION.search(text):
        return (0.0, 1.0)
    return None


@dataclass
class Record:
    """One reported mean, with whatever else was reported alongside it."""

    mean: float
    n: int
    mean_decimals: int
    sd: Optional[float] = None
    sd_decimals: Optional[int] = None
    unit: str = ""
    lower: Optional[float] = None
    upper: Optional[float] = None
    integer_data: bool = False
    items: int = 1
    key: str = ""
    # The title of the measure. Used to tell a percentage apart from a
    # change in a percentage, which the unit alone cannot do.
    title: str = ""
    # An interval reported alongside the mean: a confidence interval, an
    # interquartile range or an observed minimum and maximum. Kept apart
    # from `lower` and `upper`, which are the limits of the measure itself.
    interval_lower: Optional[float] = None
    interval_upper: Optional[float] = None


@dataclass
class AuditReport:
    """What the checks found across a set of records."""

    results: list = field(default_factory=list)
    n_records: int = 0

    def failures(self, check: Optional[str] = None) -> list:
        return [
            (record, result)
            for record, result in self.results
            if not result.passed and (check is None or result.check == check)
        ]

    def counts(self) -> dict:
        """Applied and failed, per check."""
        applied: Counter = Counter()
        failed: Counter = Counter()
        for _, result in self.results:
            applied[result.check] += 1
            if not result.passed:
                failed[result.check] += 1
        return {
            check: {
                "applied": applied[check],
                "failed": failed[check],
                "rate": failed[check] / applied[check] if applied[check] else 0.0,
            }
            for check in sorted(applied)
        }

    def summary(self) -> str:
        lines = [f"{self.n_records} reported statistics", ""]
        lines.append(f"{'check':<12} {'applied':>8} {'failed':>8} {'rate':>8}")
        for check, row in self.counts().items():
            lines.append(
                f"{check:<12} {row['applied']:>8} {row['failed']:>8} "
                f"{row['rate']:>7.2%}"
            )
        return "\n".join(lines)


def audit(records: Iterable[Record]) -> AuditReport:
    """Apply every check that each record supports.

    A check is skipped rather than passed when the record does not carry
    what it needs. A GRIM result on a measure that was never integer valued
    would be noise, so GRIM runs only where `integer_data` says so, and the
    bound checks run only where limits are known or can be inferred.
    """
    report = AuditReport()

    for record in records:
        report.n_records += 1

        if record.interval_lower is not None and record.interval_upper is not None:
            report.results.append(
                (
                    record,
                    interval_contains_mean(
                        record.mean, record.interval_lower, record.interval_upper
                    ),
                )
            )

        lower, upper = record.lower, record.upper
        if lower is None or upper is None:
            inferred = infer_bounds(record.unit, record.title)
            if inferred:
                lower, upper = inferred

        if lower is not None and upper is not None and upper > lower:
            report.results.append((record, mean_bound(record.mean, lower, upper)))
            if record.sd is not None:
                report.results.append(
                    (
                        record,
                        sd_bound(record.mean, record.sd, lower, upper, record.n),
                    )
                )

        if record.integer_data:
            result = grim(
                record.mean, record.n, record.mean_decimals, record.items
            )
            # An uninformative GRIM pass is not evidence of anything, so it
            # is left out of the denominator rather than counted as a pass.
            if result.detail and result.detail.get("informative"):
                report.results.append((record, result))
                if record.sd is not None and record.sd_decimals is not None:
                    report.results.append(
                        (
                            record,
                            grimmer(
                                record.mean,
                                record.sd,
                                record.n,
                                record.mean_decimals,
                                record.sd_decimals,
                            ),
                        )
                    )

    return report


def terminal_digits(values: Sequence[float], decimals: int = 1) -> dict:
    """Distribution of final reported digits, with a uniformity test.

    Under most real measurement processes the last reported digit is close
    to uniform over 0 to 9. Strong departures can mean heaping on round
    numbers, over-rounding, or a reporting pipeline doing something
    unintended. It is a weak signal and it is easy to over-read: a measure
    recorded in steps of 0.5 will fail this badly while being perfectly
    honest. Treat it as a question, not a finding.
    """
    digits = []
    for value in values:
        scaled = round(abs(value) * 10 ** decimals)
        digits.append(int(scaled % 10))
    if not digits:
        return {"n": 0}

    observed = Counter(digits)
    n = len(digits)
    expected = n / 10
    chi2 = sum(
        (observed.get(d, 0) - expected) ** 2 / expected for d in range(10)
    )
    return {
        "n": n,
        "counts": {d: observed.get(d, 0) for d in range(10)},
        "chi2": chi2,
        "df": 9,
        # Wilson-Hilferty, so the module stays free of scipy.
        "p_approx": _chi2_sf(chi2, 9),
    }


def _chi2_sf(chi2: float, df: int) -> float:
    """Upper tail of a chi-square, via the Wilson-Hilferty approximation."""
    if chi2 <= 0:
        return 1.0
    z = ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return 0.5 * math.erfc(z / math.sqrt(2))
