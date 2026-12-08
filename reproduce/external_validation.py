"""Transfer the frozen AA6082 model to the Zheng fast-heated sheet series."""

import csv
from itertools import combinations

import numpy as np

from design_transfer import (
    BAND, GRID, NOISE, ROOT, calibrate, covariance_design, gaussian_fit, make_prior, response, save,
)


PREDICTIVE_VARIANCE = "Predictive variance"
STRENGTH_SPAN = "Nominal strength span"
MODELS = ("Uncalibrated", "One reference", "Two-reference offset", "Clock + discrepancy")
SCREEN_MPA = 300


def prepare_design(temperatures, times, storage, *, previous_stage=None):
    curves = response(temperatures, times, storage, previous_stage=previous_stage)
    nominal = curves[:, len(GRID) // 2]
    distance = ((temperatures[:, None] - temperatures) / 20) ** 2
    distance += (np.log(times[:, None]) - np.log(times)) ** 2
    covariance = 50**2 + 20**2 * np.exp(-0.5 * distance)
    prior = make_prior(BAND)
    pairs = list(combinations(range(len(temperatures)), 2))
    a, b = np.array(pairs).T
    scores = {
        PREDICTIVE_VARIANCE: covariance_design(curves, prior, covariance, pairs, NOISE),
        STRENGTH_SPAN: np.abs(nominal[a] - nominal[b]),
    }
    return curves, covariance, prior, pairs, scores


def compare(conditions, warmup_minutes=0):
    temperatures = np.array([float(row["temperature_c"]) for row in conditions])
    times = (np.array([float(row["soak_min"]) for row in conditions]) + warmup_minutes) / 60
    curves, covariance, prior, pairs, scores = prepare_design(temperatures, times, np.zeros_like(times))
    middle = len(GRID) // 2
    nominal = curves[:, middle]
    slope = (curves[:, middle + 1] - curves[:, middle - 1]) / (GRID[middle + 1] - GRID[middle - 1])
    a, b = np.array(pairs).T
    isotherms = np.unique(temperatures)
    partitions = [("Temperature holdout", temp) for temp in isotherms]
    partitions.append(("Fixed pair", isotherms[len(isotherms) // 2]))
    selections = []
    for protocol, temp in partitions:
        candidates = np.flatnonzero((temperatures[a] != temp) & (temperatures[b] != temp))
        selected = {strategy: pairs[candidates[np.argmax(score[candidates])]] for strategy, score in scores.items()}
        selections.append((protocol, temp, selected))

    observations = np.array([float(row["ys_mpa"]) for row in conditions])
    records, references = [], []
    for protocol, temp, selected in selections:
        for strategy, pair in selected.items():
            a, b = pair
            indices = list(pair)
            assert all(temperatures[index] != temp for index in indices)
            tests = np.flatnonzero(temperatures == temp) if protocol == "Temperature holdout" else sorted(
                set(range(len(conditions))) - set(pair)
            )
            assert not set(tests).intersection(indices)
            revealed = np.full_like(observations, np.nan)
            revealed[indices] = observations[indices]
            offset, _, _ = calibrate(curves, revealed, pair, prior, NOISE)
            combined, _ = gaussian_fit(curves, revealed, pair, prior, covariance, NOISE)
            first = a if abs(slope[a]) < abs(slope[b]) else b
            single = nominal + revealed[first] - nominal[first]
            prefix = dict(extra_warmup_min=warmup_minutes, protocol=protocol,
                          withheld_temperature_c=int(temp), strategy=strategy)
            ids = [row["condition_id"] for row in conditions]
            references.append(dict(**prefix, first_reference=ids[a], first_mpa=revealed[a],
                                   second_reference=ids[b], second_mpa=revealed[b], one_reference=ids[first]))
            for i in tests:
                records.append(dict(**prefix, condition_id=ids[i], temperature_c=conditions[i]["temperature_c"],
                                    soak_min=conditions[i]["soak_min"], measured_mpa=observations[i],
                                    **dict(zip(MODELS, (nominal[i], single[i], offset[i], combined[i]), strict=True))))
    return records, references


def metrics(records):
    for warmup in sorted({row["extra_warmup_min"] for row in records}):
        runs = [row for row in records if row["extra_warmup_min"] == warmup]
        for protocol in ("Temperature holdout", "Fixed pair"):
            subsets = {strategy: [row for row in runs if row["protocol"] == protocol and row["strategy"] == strategy]
                       for strategy in (PREDICTIVE_VARIANCE, STRENGTH_SPAN)}
            common = set.intersection(*({row["condition_id"] for row in group} for group in subsets.values()))
            for strategy, rows in subsets.items():
                groups = {"All targets": rows}
                if protocol == "Temperature holdout":
                    for temp in sorted({row["withheld_temperature_c"] for row in rows}):
                        groups[f"{temp} °C"] = [row for row in rows if row["withheld_temperature_c"] == temp]
                else:
                    groups["Common targets"] = [row for row in rows if row["condition_id"] in common]
                for scope, group in groups.items():
                    measured = np.array([row["measured_mpa"] for row in group])
                    for model in MODELS:
                        forecast = np.array([row[model] for row in group])
                        error = forecast - measured
                        passes, observed_passes = forecast >= SCREEN_MPA, measured >= SCREEN_MPA
                        yield dict(extra_warmup_min=warmup, protocol=protocol, strategy=strategy, scope=scope,
                                   model=model, n=len(group), mae=np.mean(abs(error)), rmse=np.sqrt(np.mean(error**2)),
                                   bias=np.mean(error), observed_passes=int(observed_passes.sum()),
                                   false_passes=int((passes & ~observed_passes).sum()),
                                   false_rejects=int((~passes & observed_passes).sum()))


def main():
    with (ROOT / "external_zheng.csv").open(encoding="utf-8", newline="") as stream:
        conditions = list(csv.DictReader(stream))
    assert len(conditions) == 12 and len({row["condition_id"] for row in conditions}) == 12
    records, references = [], []
    for extra in (0, 2):
        predicted, selected = compare(conditions, extra)
        records.extend(predicted)
        references.extend(selected)
    save("external_predictions", records)
    save("external_pairs", references)
    save("external_metrics", list(metrics(records)))


if __name__ == "__main__":
    main()
