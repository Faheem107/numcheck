#!/usr/bin/env python3
"""Audit the reported means in the ClinicalTrials.gov sample.

    python examples/run_audit.py

Writes results/summary.csv, results/failures.csv, results/digits.csv and
results/checks.png.

The analysis is split in two, and the split matters more than any of the
numbers. The first part uses only checks that assume nothing beyond what
the registry itself states: an interval has to contain the mean it is
reported for, and a percentage has to lie between 0 and 100 with a
standard deviation no larger than a bounded variable can have. A failure
there is arithmetic, not opinion.

The second part runs GRIM on scale scores, which requires assuming the
underlying responses were whole numbers. That assumption is often wrong.
It is reported separately and as a question.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from numcheck import Record, audit, infer_bounds, terminal_digits  # noqa: E402
from numcheck.checks import decimal_places  # noqa: E402

DATA = ROOT / "data" / "outcomes.csv"
RESULTS = ROOT / "results"

# Units whose per-person values are plausibly whole numbers. Scale scores
# are the usual GRIM target: a questionnaire totalled over integer items
# gives an integer per person. "Plausibly" is doing real work in that
# sentence, which is why these results are reported apart from the rest.
INTEGER_UNITS = {
    "score on a scale",
    "scores on a scale",
    "units on a scale",
    "score",
    "scores",
    "points",
    "number of episodes",
    "number of events",
    "count",
    "counts",
}


def _f(text):
    text = (text or "").strip()
    try:
        return float(text)
    except ValueError:
        return None


def load():
    rows = list(csv.DictReader(open(DATA)))
    records = []
    for row in rows:
        mean = _f(row["mean"])
        try:
            n = int(row["n"])
        except (ValueError, KeyError):
            continue
        if mean is None or n < 2:
            continue
        unit = (row["unit"] or "").strip()
        records.append(
            Record(
                mean=mean,
                n=n,
                mean_decimals=int(row["mean_decimals"] or 0),
                sd=_f(row["sd"]),
                sd_decimals=int(row["sd_decimals"]) if row["sd_decimals"] else None,
                unit=unit,
                title=(row["title"] or "").strip(),
                interval_lower=_f(row["lower_limit"]),
                interval_upper=_f(row["upper_limit"]),
                integer_data=unit.lower() in INTEGER_UNITS,
                key=f"{row['nct_id']}:{row['measure_index']}:{row['group_id']}",
            )
        )
    return rows, records


def main() -> int:
    if not DATA.exists():
        print("run data/fetch_trials.py first", file=sys.stderr)
        return 1
    RESULTS.mkdir(exist_ok=True)

    rows, records = load()
    print(f"{len(records)} reported means from "
          f"{len({r.key.split(':')[0] for r in records})} trials\n")

    report = audit(records)
    print(report.summary())

    counts = report.counts()
    with open(RESULTS / "summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "assumes", "applied", "failed", "rate"])
        assumes = {
            "interval": "nothing",
            "mean_bound": "the measure is a percentage or proportion",
            "sd_bound": "the measure is a percentage or proportion",
            "grim": "the raw values were whole numbers",
            "grimmer": "the raw values were whole numbers",
        }
        for check, row in counts.items():
            writer.writerow(
                [check, assumes.get(check, ""), row["applied"],
                 row["failed"], f"{row['rate']:.4f}"]
            )

    failures = report.failures()
    with open(RESULTS / "failures.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["key", "check", "mean", "sd", "n", "unit", "reason"]
        )
        for record, result in failures:
            writer.writerow(
                [record.key, result.check, record.mean,
                 "" if record.sd is None else record.sd,
                 record.n, record.unit, result.reason]
            )

    # Which trials do the assumption-free failures come from? If one trial
    # supplied many of them it is one reporting mistake, not many.
    hard = [
        (rec, res)
        for rec, res in failures
        if res.check in ("interval", "mean_bound", "sd_bound")
    ]
    trials = Counter(rec.key.split(":")[0] for rec, _ in hard)
    print(f"\nassumption-free failures: {len(hard)} "
          f"across {len(trials)} trials")
    if trials:
        print("most affected trials:")
        for nct, count in trials.most_common(5):
            print(f"  {nct}  {count}")

    # ------------------------------------------------------ digit check
    means = [r.mean for r in records]
    digits = terminal_digits(means, decimals=1)
    with open(RESULTS / "digits.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["digit", "count", "share"])
        for digit, count in digits["counts"].items():
            writer.writerow([digit, count, f"{count / digits['n']:.5f}"])
    print(f"\nterminal digit chi-square {digits['chi2']:.1f} on 9 df, "
          f"p approximately {digits['p_approx']:.3g}")

    _figure(counts, digits)
    return 0


def _figure(counts, digits):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed, skipping the figure")
        return

    order = ["interval", "mean_bound", "sd_bound", "grim", "grimmer"]
    order = [c for c in order if c in counts]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    rates = [100 * counts[c]["rate"] for c in order]
    colours = [
        "#1b4f77" if c in ("interval", "mean_bound", "sd_bound") else "#c06a3a"
        for c in order
    ]
    bars = ax.barh(range(len(order)), rates, color=colours)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlabel("per cent of applicable statistics that fail")
    ax.set_title("Failure rate by check")
    for bar, check in zip(bars, order):
        ax.text(
            bar.get_width() + max(rates) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{counts[check]['failed']} of {counts[check]['applied']}",
            va="center", fontsize=8,
        )
    ax.set_xlim(0, max(rates) * 1.35 if max(rates) else 1)
    ax.text(
        0.98, 0.95,
        "blue: assumes nothing beyond the reported numbers\n"
        "orange: assumes the raw data were whole numbers",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        color="#555",
    )

    ax = axes[1]
    share = [100 * digits["counts"][d] / digits["n"] for d in range(10)]
    ax.bar(range(10), share, color="#6d93b0")
    ax.axhline(10, color="#c06a3a", ls="--", lw=1.5)
    ax.set_xticks(range(10))
    ax.set_xlabel("last reported digit")
    ax.set_ylabel("per cent")
    ax.set_title(f"Terminal digits of {digits['n']} reported means")

    fig.tight_layout()
    fig.savefig(RESULTS / "checks.png", dpi=150)
    print(f"wrote {RESULTS / 'checks.png'}")


if __name__ == "__main__":
    raise SystemExit(main())
