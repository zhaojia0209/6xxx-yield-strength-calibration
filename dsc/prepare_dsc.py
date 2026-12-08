"""Build a condition-level 6xxx DSC/strength dataset from the released DSCorr archive."""
import argparse
import ast
from collections import defaultdict
import csv
from hashlib import md5
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "DSCorr-v1.0.0.zip"
KNOWN_MD5 = "1094999c7818c7e3050528ccd0ea10da"


def canonical_map(source_code):
    for statement in ast.parse(source_code).body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "NAME_MAP" for target in statement.targets
        ):
            return ast.literal_eval(statement.value)
    raise ValueError("Missing DSCorr condition-name map")


def interpolate(curve, grid):
    ordered = sorted((float(t), float(q)) for t, q in curve.items())
    temperature, heat_flow = np.asarray(ordered).T
    if temperature[0] > grid[0] or temperature[-1] < grid[-1]:
        raise ValueError("DSC curve does not cover the common temperature grid")
    return np.interp(grid, temperature, heat_flow)


def build(source, out):
    if md5(source.read_bytes()).hexdigest() != KNOWN_MD5:
        raise ValueError("DSCorr ZIP checksum does not match the v1.0.0 release")
    with ZipFile(source) as archive:
        raw = json.loads(archive.read("dscorr/6xxx.json"))
        corrected = json.loads(archive.read("dscorr/6xxx_baseline_corrected.json"))
        aliases = canonical_map(archive.read("dscorr/src/setup.py").decode())
    if raw.keys() != corrected.keys():
        raise ValueError("Raw and corrected curves have different record IDs")
    grouped = defaultdict(list)
    unlabeled = []
    grid = np.arange(50.0, 581.0, 2.0)
    for record, (curve, properties) in corrected.items():
        raw_curve, raw_properties = raw[record]
        if raw_properties != properties:
            raise ValueError(f"Raw and corrected mechanical labels disagree for {record}")
        if properties[0] is None:
            unlabeled.append(record)
            continue
        matched = re.fullmatch(r"(.*)[-_]0\d(.*)", record)
        if not matched or matched[1] + matched[2] not in aliases:
            raise ValueError(f"Unrecognized labeled DSCorr ID {record}")
        name = aliases[matched[1] + matched[2]]
        grouped[name].append((record, properties, interpolate(curve, grid), interpolate(raw_curve, grid)))
    rows, x, raw_x = [], [], []
    for name, entries in sorted(grouped.items()):
        if len({tuple(entry[1]) for entry in entries}) != 1:
            raise ValueError(f"Experimental labels disagree across repeated scans of {name}")
        ids, labels, curves, raw_curves = zip(*entries, strict=True)
        x.append(np.mean(curves, axis=0))
        raw_x.append(np.mean(raw_curves, axis=0))
        rows.append({"condition_id": name, "alloy": "AA" + name.split("_")[0], "ys_mpa": labels[0][0],
                     "n_scans": len(entries), "source_record_ids": "|".join(ids),
                     "source_doi": "10.5281/zenodo.18936092"})
    out.mkdir(parents=True, exist_ok=True)
    with (out / "dsc_conditions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out / "dsc_unlabeled_ids.txt").write_text("\n".join(sorted(unlabeled)) + "\n", encoding="utf-8")
    np.savez_compressed(out / "dsc_curves.npz", temperature=grid, corrected=np.array(x), raw=np.array(raw_x))
    print(f"DSCorr: {sum(r['n_scans'] for r in rows)} labeled scans, {len(rows)} treatment conditions, {len(unlabeled)} unlabeled scans")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=HERE / "data")
    args = parser.parse_args()
    build(args.source, args.out)
