"""Recalculate the tensile evaluation for the DOI-documented source set."""

from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reproduce"))
from design_transfer import prior_strength_covariance
from few_shot import TransferSeries
from reference_budget import reference_sets
from score_transfer import score
from transfer_stacking import EXPERTS, TEMPLATE, PENALTIES, stacked_fit, source_weights

BENCH = "AA6082 benchmark"
C = "Condition holdout"
T = "Temperature holdout"
CLOCK = "Clock + discrepancy"
BASE = ("Uncalibrated", "Offset", CLOCK)
STACK = "Source-held-out stack"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def group(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def evaluate(input_rows):
    output, budgets, uniform = [], [], []
    for (setting, publication, series), rows in group(input_rows, "setting", "doi", "series").items():
        model = TransferSeries(rows)
        covariance = prior_strength_covariance(model.curves, model.prior, model.cov)
        for protocol in rows[0]["protocols"].split("|"):
            folds = ([[index] for index in range(len(rows))] if protocol == C else
                     [np.flatnonzero(model.temperature == temp) for temp in np.unique(model.temperature)])
            for fold in folds:
                test = np.array(fold)
                available = tuple(int(index) for index in np.flatnonzero(~np.isin(range(len(rows)), test)))
                assert len(available) >= 2
                common = dict(setting=setting, protocol=protocol, doi=publication, series=series)
                pair = model.selected(test)

                def prediction(name, refs, values):
                    for index, forecast in zip(test, values, strict=True):
                        yield dict(**common, model=name, condition_id=model.ids[index],
                                   temperature_c=model.temperature[index], time_h=model.time[index],
                                   references=" | ".join(model.ids[j] for j in refs),
                                   observed_mpa=model.observed[index], prediction_mpa=forecast)

                fitted, _ = model.fit(pair, test, classical_ml=True)
                for name, values in fitted.items():
                    output.extend(prediction(name, pair, values))
                if setting != BENCH:
                    continue
                budgets.extend(dict(**row, budget=0) for row in prediction(BASE[0], (), model.nominal[test]))
                for design, refs in reference_sets(model, covariance, test, available):
                    if design != "Nested design":
                        continue
                    values, _ = model.fit(refs, test)
                    for name in BASE[1:]:
                        budgets.extend(dict(**row, budget=len(refs)) for row in prediction(name, refs, values[name]))
                losses = np.array([
                    np.abs(model.fit(refs, test)[0][CLOCK] - model.observed[test])
                    for refs in combinations(available, 2)
                ])
                uniform.extend(dict(**common, condition_id=model.ids[i], expected_mae_mpa=mae)
                               for i, mae in zip(test, losses.mean(axis=0), strict=True))
    return output, budgets, uniform


def source_stack(output):
    development = [r for r in output if not r["setting"].startswith("Grade ")]
    folds = group(development, "setting", "doi", "series", "protocol", "condition_id")
    base = [rows[0] for rows in folds.values()]
    sources = np.array([r["doi"] for r in base])
    protocols = np.array([r["protocol"] for r in base])
    obs = np.array([r["observed_mpa"] for r in base])
    yhat = np.array([[next(r["prediction_mpa"] for r in rows if r["model"] == expert)
                      for expert in EXPERTS] for rows in folds.values()])
    prior = TEMPLATE.mean(axis=0, keepdims=True)
    configurations = []
    for source in sorted(set(sources)):
        outer = sources == source
        alternatives = {}
        for penalty in PENALTIES:
            losses = []
            for validation in sorted(set(sources[~outer])):
                inner = sources == validation
                train = ~outer & ~inner
                weights = stacked_fit(yhat[train], obs[train],
                                     source_weights(sources[train], protocols[train]), prior, penalty)
                delta = np.abs(yhat[inner] @ weights.ravel() - obs[inner])
                losses.append(source_weights(sources[inner], protocols[inner]) @ delta)
            alternatives[penalty] = np.mean(losses)
        penalty = min(alternatives, key=lambda x: (alternatives[x], -x))
        weights = stacked_fit(yhat[~outer], obs[~outer], source_weights(sources[~outer], protocols[~outer]),
                              prior, penalty).ravel()
        configurations.append(dict(test_doi=source, penalty=penalty, **dict(zip(EXPERTS, weights, strict=True))))
        for index, fit in zip(np.flatnonzero(outer), yhat[outer] @ weights, strict=True):
            output.append(dict(base[index], model=STACK, prediction_mpa=fit))
    return configurations


def summarize(rows, *fields):
    for labels, members in group(rows, *fields).items():
        yield dict(zip(fields, labels, strict=True), **score(
            [float(r["observed_mpa"]) for r in members], [float(r["prediction_mpa"]) for r in members]))


def main():
    data, results = ROOT / "Data", ROOT / "Results"
    results.mkdir(exist_ok=True)
    predictions, budgets, uniform = evaluate(read(data / "Tensile_Conditions.csv"))
    weights = source_stack(predictions)
    components = []
    for (name, series, temperature), rows in group(
        (r for r in predictions if r["setting"] == BENCH and r["protocol"] == T and r["model"] in BASE),
        "model", "series", "temperature_c"
    ).items():
        delta = np.array([r["prediction_mpa"] - r["observed_mpa"] for r in rows])
        components.append(dict(model=name, series=series, temperature_c=temperature, n=len(rows),
                               mean_error_mpa=delta.mean(), centered_mse=np.var(delta)))
    write(results / "Predictions.csv", predictions)
    write(results / "Scores.csv", summarize(predictions, "setting", "protocol", "model"))
    write(results / "Reference_budget_scores.csv", summarize(budgets, "setting", "protocol", "model", "budget"))
    write(results / "Reference_budget_predictions.csv", budgets)
    write(results / "Uniform_pair_errors.csv", uniform)
    write(results / "Isotherm_errors.csv", components)
    write(results / "Stack_outer_weights.csv", weights)
    print(f"{len(predictions)} predictions scored on {len(set(r['condition_id'] for r in predictions))} conditions")


if __name__ == "__main__":
    main()
