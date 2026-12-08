"""Compare nested reference budgets on the same six holdout settings."""
from collections import defaultdict
from itertools import combinations
from statistics import mean

import numpy as np

from design_transfer import NOISE, ROOT, prior_strength_covariance, save
from few_shot import BASELINE, PHASE_GP, TransferSeries, validation_series
from score_transfer import SETTINGS, read, score


MODELS = (BASELINE, "Clock + discrepancy", PHASE_GP)
MAX_BUDGET = 4
STACK = "Study-validated residual stacking"


def folds(series, protocol):
    if protocol == "Condition holdout":
        return [np.array([index]) for index in range(len(series.ids))]
    return [np.flatnonzero(series.temperature == temperature)
            for temperature in np.unique(series.temperature)]


def design_score(full, references):
    columns = full[:, references]
    gram = full[np.ix_(references, references)] + NOISE**2 * np.eye(len(references))
    return np.sum(columns.T * np.linalg.solve(gram, columns.T)) / len(full)


def reference_sets(series, full, test, eligible):
    pair = series.selected(test)
    best_member = max(pair, key=lambda index: design_score(full, (index,)))
    best_single = max(eligible, key=lambda index: design_score(full, (index,)))
    yield "Nested design", (best_member,)
    yield "Best single design", (best_single,)
    yield "Nested design", pair
    while len(pair) < MAX_BUDGET:
        extra = max((index for index in eligible if index not in pair),
                    key=lambda index: design_score(full, (*pair, index)))
        pair = (*pair, extra)
        yield "Nested design", pair


def audit():
    predictions, random_pairs = [], []
    for (cohort, name), rows in validation_series().items():
        protocols = [protocol for study, protocol in SETTINGS if study == cohort]
        series = TransferSeries(rows)
        full = prior_strength_covariance(series.curves, series.prior, series.cov)
        checked = 0
        for protocol in protocols:
            if protocol == "Temperature holdout" and len(np.unique(series.temperature)) < 2:
                continue
            for test in folds(series, protocol):
                eligible = tuple(int(k) for k in np.flatnonzero(~np.isin(np.arange(len(rows)), test)))
                if len(eligible) < MAX_BUDGET:
                    raise ValueError(f"Insufficient references in {name}, {series.ids[test[0]]}")
                base = {"cohort": cohort, "protocol": protocol, "series": name}
                for index in test:
                    predictions.append({
                        **base, "design": "Nested design", "n_references": 0,
                        "model": "Uncalibrated", "condition_id": series.ids[index],
                        "references": "", "observed_mpa": series.observed[index],
                        "prediction_mpa": series.nominal[index],
                    })
                fit_cache = {}
                for strategy, pair in reference_sets(series, full, test, eligible):
                    values, _ = series.fit(pair, test)
                    if len(pair) == 2:
                        fit_cache[tuple(sorted(pair))] = values
                    for model in MODELS:
                        for index, predicted in zip(test, values[model], strict=True):
                            predictions.append({
                                **base, "design": strategy, "n_references": len(pair), "model": model,
                                "condition_id": series.ids[index],
                                "references": " | ".join(series.ids[a] for a in pair),
                                "observed_mpa": series.observed[index], "prediction_mpa": predicted,
                            })

                # Average the losses over all eligible pairs before aggregating targets.
                pairs = list(combinations(eligible, 2))
                absolute = {model: np.zeros(len(test)) for model in MODELS}
                for pair in pairs:
                    values = fit_cache.get(pair)
                    if values is None:
                        values, _ = series.fit(pair, test)
                    for model in MODELS:
                        absolute[model] += np.abs(values[model] - series.observed[test])
                for model, errors in absolute.items():
                    for index, total in zip(test, errors, strict=True):
                        random_pairs.append({
                            **base, "model": model, "condition_id": series.ids[index],
                            "eligible_pair_count": len(pairs),
                            "uniform_pair_expected_abs_error_mpa": total / len(pairs),
                        })
                checked += 1
        print(f"{name}: {checked} holdout folds", flush=True)
    return predictions, random_pairs


def summarize(predictions, random_pairs):
    groups, uniform = defaultdict(list), defaultdict(list)
    for row in predictions:
        key = tuple(row[k] for k in ("cohort", "protocol", "design", "n_references", "model"))
        groups[key].append(row)
    for row in random_pairs:
        key = row["cohort"], row["protocol"], row["model"]
        uniform[key].append(row["uniform_pair_expected_abs_error_mpa"])
    for (cohort, protocol, design, n_references, model), rows in groups.items():
        total = SETTINGS[cohort, protocol]
        if len(rows) != total or len({(r["series"], r["condition_id"]) for r in rows}) != total:
            raise ValueError(f"Inconsistent scoring set for {(cohort, protocol, design, n_references, model)}")
        expected = uniform.get((cohort, protocol, model)) if n_references == 2 else None
        yield {
            "cohort": cohort, "protocol": protocol, "design": design, "n_references": n_references,
            "model": model, **score([r["observed_mpa"] for r in rows],
                                    [r["prediction_mpa"] for r in rows]),
            "uniform_pair_expected_mae": mean(expected) if expected else "",
        }


def check_original_pair(predictions):
    archived = {(r["cohort"], r["protocol"], r["series"], r["condition_id"], r["model"]): r
                for r in read(ROOT / "results" / "few_shot_predictions.csv")}
    for r in predictions:
        if r["n_references"] != 2:
            continue
        key = tuple(r[k] for k in ("cohort", "protocol", "series", "condition_id", "model"))
        original = archived[key]
        if (r["references"] != " | ".join((original["first_reference"], original["second_reference"]))
                or not np.isclose(r["prediction_mpa"], float(original["prediction_mpa"]),
                                  rtol=0, atol=1e-8)):
            raise ValueError(f"Original two-reference protocol changed for {key}")


def source_sensitivity():
    by_source = defaultdict(dict)
    for row in read(ROOT / "results" / "stacking_source_comparison.csv"):
        by_source[row["publication"]][row["model"]] = float(row["mae"])
    for comparator in ("Evidence-weighted calibration", "Residual SVR", PHASE_GP):
        gaps = [values[STACK] - values[comparator] for values in by_source.values()]
        omissions = [mean(gaps[:i] + gaps[i+1:]) for i in range(len(gaps))]
        yield {
            "comparator": comparator, "n_sources": len(gaps),
            "stack_wins": sum(gap < 0 for gap in gaps), "stack_minus_comparator_mae": mean(gaps),
            "delete_one_min_mpa": min(omissions), "delete_one_max_mpa": max(omissions),
        }


if __name__ == "__main__":
    predictions, random_pairs = audit()
    check_original_pair(predictions)
    save("reference_budget_predictions", predictions)
    save("reference_budget_uniform_pairs", random_pairs)
    save("reference_budget_scores", list(summarize(predictions, random_pairs)))
    save("stacking_source_sensitivity", list(source_sensitivity()))
