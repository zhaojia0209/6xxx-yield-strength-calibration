"""Score matched held-out strength predictions and matched bake increments."""
import csv
from collections import defaultdict
from math import fsum, sqrt
from pathlib import Path
from statistics import mean, pstdev


ROOT = Path(__file__).resolve().parent
SETTINGS = {
    ("Benchmark AA6082", "Condition holdout"): 73,
    ("Benchmark AA6082", "Temperature holdout"): 62,
    ("External AA6082", "Temperature holdout"): 12,
    ("T4 AA6082", "Condition holdout"): 7,
    ("AA6061 compositions", "Condition holdout"): 48,
    ("Post-peak AA6082", "Temperature holdout"): 17,
}
PRIMARY = (
    "Uncalibrated", "Offset", "Clock + discrepancy", "Clock-slope ridge",
    "Kernel residual", "Schedule GP", "Phase-informed GP", "TabPFN v2",
    "Residual TabPFN v2", "Residual SVR", "Residual Extra Trees",
    "Evidence-weighted calibration", "Study-validated residual stacking",
)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def score(observed, predicted):
    errors = [fit - actual for actual, fit in zip(observed, predicted, strict=True)]
    squared_error = fsum(error ** 2 for error in errors)
    center = mean(observed)
    total_squares = fsum((value - center) ** 2 for value in observed)
    return {
        "n": len(observed),
        "observed_sd_mpa": pstdev(observed),
        "mae": mean(abs(error) for error in errors),
        "rmse": sqrt(squared_error / len(observed)),
        "r2": 1 - squared_error / total_squares if total_squares else "",
    }


def transfer_scores(predictions):
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in predictions:
        setting = row["cohort"], row["protocol"]
        if setting not in SETTINGS:
            continue
        targets = grouped[setting][row["model"]]
        key = row["series"], row["condition_id"]
        if key in targets:
            raise ValueError(f"Duplicate target for {setting}, {row['model']}: {key}")
        targets[key] = (
            float(row["observed_mpa"]), row["first_reference"], row["second_reference"],
            float(row["prediction_mpa"]),
        )
    rows = []
    all_models = set(grouped[next(iter(SETTINGS))])
    for setting, count in SETTINGS.items():
        models = grouped[setting]
        if set(models) != all_models or not set(PRIMARY) <= set(models):
            raise ValueError(f"Incomplete model matrix for {setting}")
        baseline = {key: values[:3] for key, values in models["Uncalibrated"].items()}
        if len(baseline) != count:
            raise ValueError(f"Unexpected held-out count for {setting}")
        for model, targets in models.items():
            if baseline != {key: values[:3] for key, values in targets.items()}:
                raise ValueError(f"Mismatched targets, strengths or references for {setting}, {model}")
            rows.append({
                "cohort": setting[0], "protocol": setting[1],
                "model": model, "primary": model in PRIMARY,
                **score([v[0] for v in targets.values()], [v[3] for v in targets.values()]),
            })
    return rows


def bake_scores(predictions):
    rows = []
    for response, observed, models in (
        ("Final strength", "observed_after_mpa", {
            "Retained state": "carried_after_mpa",
            "Retained state + offset": "carried_with_offset_after_mpa",
            "Reset state": "reset_after_mpa",
        }),
        ("Matched increment", "observed_increment_mpa", {
            "Retained state": "modeled_increment_mpa",
        }),
    ):
        matched = [row for row in predictions if row[observed]]
        for model, predicted in models.items():
            rows.append({
                "response": response, "model": model,
                **score([float(row[observed]) for row in matched],
                        [float(row[predicted]) for row in matched]),
            })
    return rows


def main():
    results = ROOT / "results"
    predictions = read(results / "few_shot_predictions.csv") + read(results / "stacking_predictions.csv")
    write(results / "transfer_scores.csv", transfer_scores(predictions))
    write(results / "paint_bake_scores.csv", bake_scores(read(results / "paint_bake_predictions.csv")))


if __name__ == "__main__":
    main()
