"""Command line interface.

    numcheck one --mean 3.47 --n 25 --decimals 2 --integer
    numcheck table reported.csv --integer-units "score on a scale"
"""

from __future__ import annotations

import argparse
import csv
import sys
from typing import Optional

from .audit import Record, audit, infer_bounds, terminal_digits
from .checks import decimal_places, grim, grimmer, max_sd, sd_bound
from .sprite import sprite


def _float(text: str) -> Optional[float]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _int(text: str) -> Optional[int]:
    value = _float(text)
    return int(value) if value is not None else None


def cmd_one(args) -> int:
    decimals = (
        args.decimals
        if args.decimals is not None
        else decimal_places(args.mean_text)
    )
    mean = float(args.mean_text)

    if args.integer:
        result = grim(mean, args.n, decimals, args.items)
        informative = result.detail.get("informative")
        status = "pass" if result.passed else "FAIL"
        print(f"grim      {status}  {result.reason}")
        if not informative:
            print(
                "          (uninformative: with n this large every value at "
                f"{decimals} dp is reachable)"
            )
        if args.sd is not None:
            sd_dec = (
                args.sd_decimals
                if args.sd_decimals is not None
                else decimal_places(args.sd_text)
            )
            g = grimmer(mean, args.sd, args.n, decimals, sd_dec)
            print(f"grimmer   {'pass' if g.passed else 'FAIL'}  {g.reason}")

    if args.lower is not None and args.upper is not None:
        print(
            f"max sd    {max_sd(mean, args.lower, args.upper, args.n):.4f} "
            f"for a mean of {mean} on [{args.lower}, {args.upper}]"
        )
        if args.sd is not None:
            b = sd_bound(mean, args.sd, args.lower, args.upper, args.n)
            print(f"sd_bound  {'pass' if b.passed else 'FAIL'}  {b.reason}")

    if not args.integer and args.lower is None:
        print(
            "nothing to check: pass --integer for GRIM, or --lower and "
            "--upper for the bound checks",
            file=sys.stderr,
        )
        return 2
    return 0


def _records_from_csv(path: str, integer_units) -> list:
    integer_units = {u.strip().lower() for u in integer_units or []}
    records = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            mean = _float(row.get("mean", ""))
            n = _int(row.get("n", ""))
            if mean is None or not n or n < 2:
                continue
            unit = (row.get("unit") or "").strip()
            records.append(
                Record(
                    mean=mean,
                    n=n,
                    mean_decimals=_int(row.get("mean_decimals", ""))
                    or decimal_places(row.get("mean", "")),
                    sd=_float(row.get("sd", "")),
                    sd_decimals=_int(row.get("sd_decimals", "")),
                    unit=unit,
                    title=(row.get("title") or "").strip(),
                    interval_lower=_float(row.get("lower_limit", "")),
                    interval_upper=_float(row.get("upper_limit", "")),
                    integer_data=unit.lower() in integer_units,
                    key=f"{row.get('nct_id', '')}:{row.get('measure_index', '')}"
                    f":{row.get('group_id', '')}",
                )
            )
    return records


def cmd_table(args) -> int:
    records = _records_from_csv(args.path, args.integer_units)
    if not records:
        print("no usable rows", file=sys.stderr)
        return 1

    report = audit(records)
    print(report.summary())

    failures = report.failures()
    if failures:
        print(f"\nfirst {min(args.show, len(failures))} failures:\n")
        for record, result in failures[: args.show]:
            print(f"  [{result.check}] {record.key}")
            print(f"    {result.reason}")

    if args.out:
        with open(args.out, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["key", "check", "passed", "mean", "sd", "n", "unit", "reason"]
            )
            for record, result in report.results:
                writer.writerow(
                    [
                        record.key,
                        result.check,
                        int(result.passed),
                        record.mean,
                        "" if record.sd is None else record.sd,
                        record.n,
                        record.unit,
                        result.reason,
                    ]
                )
        print(f"\nwrote {args.out}")
    return 0


def cmd_digits(args) -> int:
    values = []
    with open(args.path, newline="") as handle:
        for row in csv.DictReader(handle):
            value = _float(row.get(args.column, ""))
            if value is not None:
                values.append(value)
    stats = terminal_digits(values, args.decimals)
    if not stats.get("n"):
        print("no values found", file=sys.stderr)
        return 1
    print(f"{stats['n']} values, last digit at {args.decimals} dp\n")
    total = stats["n"]
    for digit, count in stats["counts"].items():
        bar = "#" * int(60 * count / max(stats["counts"].values()))
        print(f"  {digit}  {count:7d}  {count / total:6.2%}  {bar}")
    print(f"\nchi-square {stats['chi2']:.1f} on 9 df, p approximately "
          f"{stats['p_approx']:.3g}")
    return 0


def cmd_sprite(args) -> int:
    decimals = (
        args.decimals
        if args.decimals is not None
        else decimal_places(args.mean_text)
    )
    result = sprite(
        float(args.mean_text),
        args.sd,
        args.n,
        args.lo,
        args.hi,
        decimals=decimals,
        n_samples=args.samples,
        seed=args.seed,
    )
    print(result.summary())
    if not result.any_found:
        print(
            "\nthis is a failed search, not a proof of impossibility: "
            "the reconstruction is a hill climb"
        )
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="numcheck", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    one = sub.add_parser("one", help="check a single reported statistic")
    one.add_argument("--mean", dest="mean_text", required=True,
                     help="the reported mean, as printed")
    one.add_argument("--n", type=int, required=True)
    one.add_argument("--decimals", type=int,
                     help="defaults to the decimals in --mean as written")
    one.add_argument("--sd", dest="sd_text", default=None)
    one.add_argument("--sd-decimals", type=int)
    one.add_argument("--items", type=int, default=1,
                     help="items averaged per person for a scale score")
    one.add_argument("--integer", action="store_true",
                     help="the raw data were whole numbers, so run GRIM")
    one.add_argument("--lower", type=float, help="lower limit of the measure")
    one.add_argument("--upper", type=float, help="upper limit of the measure")
    one.set_defaults(func=cmd_one)

    table = sub.add_parser("table", help="audit a CSV of reported statistics")
    table.add_argument("path")
    table.add_argument("--integer-units", nargs="*", default=[],
                       help="units whose raw data are whole numbers")
    table.add_argument("--show", type=int, default=10)
    table.add_argument("--out", help="write every result to this CSV")
    table.set_defaults(func=cmd_table)

    spr = sub.add_parser(
        "sprite", help="reconstruct samples matching a mean and SD"
    )
    spr.add_argument("--mean", dest="mean_text", required=True)
    spr.add_argument("--sd", type=float, required=True)
    spr.add_argument("--n", type=int, required=True)
    spr.add_argument("--lo", type=int, required=True,
                     help="smallest value the scale allows")
    spr.add_argument("--hi", type=int, required=True,
                     help="largest value the scale allows")
    spr.add_argument("--decimals", type=int)
    spr.add_argument("--samples", type=int, default=5)
    spr.add_argument("--seed", type=int, default=0)
    spr.set_defaults(func=cmd_sprite)

    digits = sub.add_parser("digits", help="terminal digit distribution")
    digits.add_argument("path")
    digits.add_argument("--column", default="mean")
    digits.add_argument("--decimals", type=int, default=1)
    digits.set_defaults(func=cmd_digits)

    args = parser.parse_args(argv)
    if args.command == "sprite":
        return args.func(args)
    if getattr(args, "sd_text", None) is not None:
        args.sd = float(args.sd_text)
    elif args.command == "one":
        args.sd = None
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
