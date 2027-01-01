"""Arithmetic consistency checks for reported summary statistics.

Some combinations of mean, standard deviation and sample size cannot come
from any dataset. This package finds them.
"""

from .audit import AuditReport, Record, audit, infer_bounds, terminal_digits
from .sprite import SpriteResult, possible, sprite
from .checks import (
    CheckResult,
    decimal_places,
    grim,
    grimmer,
    interval_contains_mean,
    max_sd,
    mean_bound,
    sd_bound,
)

__version__ = "0.1.0"

__all__ = [
    "AuditReport",
    "CheckResult",
    "Record",
    "SpriteResult",
    "audit",
    "decimal_places",
    "grim",
    "grimmer",
    "infer_bounds",
    "interval_contains_mean",
    "max_sd",
    "mean_bound",
    "possible",
    "sd_bound",
    "sprite",
    "terminal_digits",
]
