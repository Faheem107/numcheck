#!/usr/bin/env python3
"""Pull reported means and standard deviations from ClinicalTrials.gov.

    python data/fetch_trials.py --studies 1200

Writes `outcomes.csv`, one row per reported group mean, with the standard
deviation, the group size, the unit of measure and enough identifiers to
find the trial again.

Registered trials have to post their results, which makes this one of the
few large collections of reported summary statistics that is both public
and machine readable. Journal articles are neither.

ClinicalTrials.gov is a US National Library of Medicine service and its
content is in the public domain.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
API = "https://clinicaltrials.gov/api/v2/studies"
USER_AGENT = "numcheck/1.0 (https://github.com/Faheem107/numcheck)"


def _get(params: dict, retries: int = 3) -> dict:
    url = f"{API}?{urlencode(params)}"
    last = None
    for attempt in range(retries):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode())
        except Exception as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"request failed: {last}")


def _decimals(text: str) -> int:
    """Decimal places as written, which is the thing GRIM depends on.

    Read off the string rather than the parsed float, because 0.50 and 0.5
    are the same number but not the same claim: the first says the value is
    between 0.495 and 0.505.
    """
    text = text.strip()
    if "." not in text:
        return 0
    return len(text.split(".")[-1])


def extract(study: dict):
    """Pull one row per group mean out of a study's results section."""
    protocol = study.get("protocolSection", {})
    nct = protocol.get("identificationModule", {}).get("nctId", "")
    results = study.get("resultsSection", {})
    measures = results.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])

    rows = []
    for order, measure in enumerate(measures):
        if measure.get("paramType") != "MEAN":
            continue
        dispersion = measure.get("dispersionType")
        unit = (measure.get("unitOfMeasure") or "").strip()
        title = (measure.get("title") or "").strip().replace("\n", " ")

        # Group sizes live in a separate block, keyed by group id.
        sizes = {}
        for denom in measure.get("denoms", []):
            for count in denom.get("counts", []):
                gid = count.get("groupId")
                try:
                    sizes[gid] = int(str(count.get("value")).strip())
                except (TypeError, ValueError):
                    continue

        for cls in measure.get("classes", []):
            for category in cls.get("categories", []):
                for m in category.get("measurements", []):
                    value = m.get("value")
                    if value is None or str(value).strip() == "":
                        continue
                    try:
                        mean = float(value)
                    except ValueError:
                        continue
                    spread = m.get("spread")
                    try:
                        sd = float(spread) if spread not in (None, "") else None
                    except ValueError:
                        sd = None
                    gid = m.get("groupId")
                    n = sizes.get(gid)
                    if not n or n < 2:
                        continue
                    rows.append(
                        {
                            "nct_id": nct,
                            "measure_index": order,
                            "group_id": gid,
                            "title": title[:200],
                            "unit": unit[:100],
                            "dispersion": dispersion or "",
                            "n": n,
                            "mean": mean,
                            "mean_decimals": _decimals(str(value)),
                            "sd": sd if sd is not None else "",
                            "sd_decimals": _decimals(str(spread)) if sd is not None else "",
                            "lower_limit": m.get("lowerLimit") or "",
                            "upper_limit": m.get("upperLimit") or "",
                        }
                    )
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", type=int, default=1200)
    parser.add_argument("--page-size", type=int, default=50)
    parser.add_argument("--pause", type=float, default=0.3)
    args = parser.parse_args(argv)

    rows = []
    token = None
    seen_studies = 0

    while seen_studies < args.studies:
        params = {
            "filter.overallStatus": "COMPLETED",
            "query.term": "AREA[ResultsFirstPostDate]RANGE[2015-01-01,MAX]",
            "fields": "NCTId|ResultsSection",
            "pageSize": str(min(args.page_size, args.studies - seen_studies)),
        }
        if token:
            params["pageToken"] = token

        payload = _get(params)
        studies = payload.get("studies", [])
        if not studies:
            break
        for study in studies:
            rows.extend(extract(study))
        seen_studies += len(studies)
        token = payload.get("nextPageToken")
        print(
            f"  {seen_studies} studies, {len(rows)} reported means",
            file=sys.stderr,
        )
        if not token:
            break
        time.sleep(args.pause)

    if not rows:
        print("nothing retrieved", file=sys.stderr)
        return 1

    fields = list(rows[0])
    with open(HERE / "outcomes.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    (HERE / "SOURCE.txt").write_text(
        "ClinicalTrials.gov API v2, outcome measures of type MEAN\n"
        f"retrieved: {time.strftime('%Y-%m-%d')}\n"
        f"studies scanned: {seen_studies}\n"
        f"reported means: {len(rows)}\n"
        "filter: completed studies with results posted from 2015 onwards\n"
        "licence: public domain (US National Library of Medicine)\n"
    )
    print(
        f"\nwrote {len(rows)} reported means from {seen_studies} studies",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
