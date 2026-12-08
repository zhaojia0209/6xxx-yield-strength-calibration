"""Source-held-out sequential-ageing test using the frozen AA6082 model."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from design_transfer import BAND, GRID, NOISE, covariance_design, make_prior
from grohmann import PHASES, SSS, STRENGTH_EXPONENTS, STRENGTH_WEIGHTS_MPA, integrate, yield_strength


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def history(row, room_temperature):
    stages = []
    if float(row["preage_duration_min"]):
        stages.append((float(row["preage_temperature_c"]), float(row["preage_duration_min"]) / 60))
    if float(row["storage_days"]):
        stages.append((room_temperature, 24 * float(row["storage_days"])))
    return stages


def pre_bake(stages):
    """Nominal state and clock-dependent strengths at the end of the preparation."""
    if not stages:
        return SSS.copy(), np.full(GRID.size, yield_strength(SSS))
    initial = SSS
    for temperature, time_h in stages[:-1]:
        initial = integrate(temperature, [time_h], initial)[-1]
    temperature, time_h = stages[-1]
    states = integrate(temperature, time_h * np.exp(GRID), initial)
    return states[GRID.size // 2], yield_strength(states)


def select_references(rows, room_temperature):
    histories = [history(row, room_temperature) for row in rows]
    endpoints = [pre_bake(stages) for stages in histories]
    states, curves = (np.array(values) for values in zip(*endpoints, strict=True))
    terminal = np.array([stages[-1] if stages else (room_temperature, 0.0) for stages in histories])
    temp, time = terminal.T
    # In the log-time kernel a zero-duration hold has zero local covariance
    # with any positive duration. It still shares the common strength offset.
    time_distance = np.full((len(rows), len(rows)), np.inf)
    time_distance[np.ix_(time == 0, time == 0)] = 0
    positive = np.log(time[time > 0])
    time_distance[np.ix_(time > 0, time > 0)] = (positive[:, None] - positive[None, :]) ** 2
    distance = ((temp[:, None] - temp) / 20) ** 2 + time_distance
    cov = 50**2 + 20**2 * np.exp(-0.5 * distance)
    pairs = list(combinations(range(len(rows)), 2))
    ranks = covariance_design(curves, make_prior(BAND), cov, pairs, NOISE)
    audit = [dict(storage_temperature_c=room_temperature, reference_1=rows[a]["condition_id"],
                  reference_2=rows[b]["condition_id"], reduction_mpa2=float(score),
                  selected=int(i == int(np.argmax(ranks))))
             for i, ((a, b), score) in enumerate(zip(pairs, ranks, strict=True))]
    return states, pairs[int(np.argmax(ranks))], audit


def evaluate(rows, storage_temperature_c=25):
    states, selected, audit = select_references(rows, storage_temperature_c)
    measured_before = np.array([float(row["observed_before_mpa"]) for row in rows])
    observed_increment = np.array([float(row["observed_increment_mpa"]) for row in rows])
    observed_after = measured_before + observed_increment
    nominal_before = yield_strength(states)
    offset = float(np.mean(measured_before[list(selected)] - nominal_before[list(selected)]))
    post = np.array([integrate(float(r["bake_temperature_c"]), [float(r["bake_duration_min"]) / 60], state)[-1]
                     for r, state in zip(rows, states, strict=True)])
    nominal_after = yield_strength(post)
    increments = nominal_after - nominal_before
    offset_before, offset_after = nominal_before + offset, nominal_after + offset
    phase_gains = STRENGTH_WEIGHTS_MPA * (post[:, 2:5] ** STRENGTH_EXPONENTS - states[:, 2:5] ** STRENGTH_EXPONENTS)
    np.testing.assert_allclose(phase_gains.sum(axis=1), increments, atol=1e-8)
    np.testing.assert_allclose(offset_after - offset_before, increments, atol=1e-8)
    details = [dict(
        condition_id=r["condition_id"], history=r["history"], source_doi=r["doi"],
        source_locator=r["source_locator"], storage_temperature_c=storage_temperature_c,
        used_as_prebake_reference=int(i in selected), observed_before_mpa=measured_before[i],
        observed_after_mpa=observed_after[i], observed_increment_mpa=observed_increment[i],
        nominal_before_mpa=nominal_before[i], nominal_after_mpa=nominal_after[i],
        offset_before_mpa=offset_before[i], offset_after_mpa=offset_after[i],
        offset_mpa=offset, predicted_increment_mpa=increments[i],
        increment_error_mpa=increments[i]-observed_increment[i],
        gp_increment_mpa=phase_gains[i, 0], beta_double_prime_increment_mpa=phase_gains[i, 1],
        beta_prime_increment_mpa=phase_gains[i, 2],
        **{f"before_{phase}": value for phase, value in zip(PHASES, states[i], strict=True)},
        **{f"after_{phase}": value for phase, value in zip(PHASES, post[i], strict=True)},
    ) for i, r in enumerate(rows)]
    all_ids = np.arange(len(rows))
    held_both = np.flatnonzero(~np.isin(all_ids, selected))
    metrics = []
    for scope, indices in (("All post-bake observations held out", all_ids),
                           ("Both endpoints held out", held_both)):
        comparisons = (("Uncalibrated final strength", nominal_after, observed_after),
                       ("Offset-corrected final strength", offset_after, observed_after),
                       ("Bake strength increment", increments, observed_increment))
        for label, prediction, measured in comparisons:
            error = prediction[indices] - measured[indices]
            metrics.append(dict(storage_temperature_c=storage_temperature_c, comparison=label, scope=scope,
                                n=len(indices), mae_mpa=np.abs(error).mean(), rmse_mpa=np.sqrt(np.mean(error**2)),
                                bias_mpa=error.mean(), measured_mean_mpa=measured[indices].mean(),
                                predicted_mean_mpa=prediction[indices].mean(), underestimate_count=int(sum(error < 0))))
    return details, metrics, audit


def main(source, destination):
    rows = read(source)
    destination.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(("aa6016_bake_predictions", "aa6016_bake_metrics", "aa6016_bake_reference_audit")):
        results = [run[i] for run in (evaluate(rows, 25), evaluate(rows, 20))]
        write(destination / f"{name}.csv", results[0] + results[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--source", type=Path, default=root.parent / "Data" / "AA6016_Bake_Validation.csv")
    parser.add_argument("--output", type=Path, default=root / "results")
    options = parser.parse_args()
    main(options.source, options.output)
