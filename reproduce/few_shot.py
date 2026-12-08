"""Two-reference transfer with physics-based and tabular ML regressors."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVR

from design_transfer import BAND, GRID, NOISE, calibrate, gaussian_fit, load, save
from external_validation import PREDICTIVE_VARIANCE, prepare_design
from grohmann import STRENGTH_EXPONENTS, STRENGTH_WEIGHTS_MPA, integrate
from process_validation import EXTERNAL, read_csv


BASELINE = "Offset"
PHASE_GP = "Phase-informed GP"
EVIDENCE_MODEL = "Evidence-weighted calibration"
KERNEL = 20.0
INTERCEPT = 50.0


def matern(distance):
    scaled = np.sqrt(3.0) * distance
    return (1.0 + scaled) * np.exp(-scaled)


def condition_residual(covariance, residual, pair, target):
    """Return the conditional correction and log evidence up to a common constant."""
    gram = covariance[np.ix_(pair, pair)] + NOISE**2 * np.eye(len(pair))
    coefficient = np.linalg.solve(gram, residual)
    _, log_determinant = np.linalg.slogdet(gram)
    correction = covariance[np.ix_(target, pair)] @ coefficient
    return correction, -0.5 * (residual @ coefficient + log_determinant)


def phase_descriptor(temperatures, times, storage, initial_temp, initial_time):
    phase = np.empty((len(times), 3))
    histories = np.column_stack([temperatures, storage, initial_temp, initial_time])
    for temperature, delay, previous_temp, previous_time in np.unique(histories, axis=0):
        group = np.flatnonzero(np.all(histories == (temperature, delay, previous_temp, previous_time), axis=1))
        initial = integrate(25, [delay])[-1] if delay else integrate(25, [0])[-1]
        if previous_time:
            initial = integrate(previous_temp, [previous_time], initial)[-1]
        sorted_times, inverse = np.unique(times[group], return_inverse=True)
        states = integrate(temperature, sorted_times, initial)[inverse, 2:5]
        phase[group] = STRENGTH_WEIGHTS_MPA * states**STRENGTH_EXPONENTS / INTERCEPT
    return phase


class TransferSeries:
    def __init__(self, rows):
        self.rows = rows
        self.ids = [row["condition_id"] for row in rows]
        self.temperature, self.time, storage, self.observed = np.array([
            [float(row[field]) for field in ("temperature_c", "time_h", "storage_h", "ys_mpa")]
            for row in rows
        ]).T
        prior_temp = np.array([float(row.get("initial_temperature_c") or 0) for row in rows])
        prior_time = np.array([float(row.get("initial_time_h") or 0) for row in rows])
        stages = set(zip(prior_temp, prior_time, strict=True))
        if len(stages) != 1:
            raise ValueError("Each series must have a common prior artificial-aging step.")
        stage = next(iter(stages)) if prior_time[0] else None
        self.curves, self.cov, self.prior, self.pairs, scores = prepare_design(
            self.temperature, self.time, storage, previous_stage=stage
        )
        self.rank = scores[PREDICTIVE_VARIANCE]
        mid = len(GRID) // 2
        self.nominal = self.curves[:, mid]
        self.slope = (self.curves[:, mid + 1] - self.curves[:, mid - 1]) / (GRID[mid + 1] - GRID[mid - 1])
        state = phase_descriptor(self.temperature, self.time, storage, prior_temp, prior_time)
        schedule = np.column_stack([self.temperature / 20.0, np.log(self.time)])
        self.tabular = np.column_stack([schedule, self.nominal / INTERCEPT])
        self.schedule_d = cdist(schedule, schedule)
        self.phase_d = cdist(state, state)

    def fit(self, pair, test, tabpfn=None, *, classical_ml=False, length=1.0):
        pair = np.asarray(pair)
        if np.intersect1d(test, pair).size:
            raise ValueError("Reference and target schedules overlap.")
        revealed = np.full(len(self.observed), np.nan)
        revealed[pair] = self.observed[pair]
        residual = revealed[pair] - self.nominal[pair]
        offset, _, _ = calibrate(self.curves, revealed, pair, self.prior, NOISE)
        combined, _ = gaussian_fit(self.curves, revealed, pair, self.prior, self.cov, NOISE)
        centered_slope = self.slope[pair] - self.slope[pair].mean()
        clock = centered_slope @ residual / (centered_slope @ centered_slope + (NOISE / BAND)**2)
        schedule = matern(self.schedule_d / length)
        phase = matern(self.phase_d / length)
        shared = INTERCEPT**2 + BAND**2 * np.outer(self.slope, self.slope)
        index = np.ix_(test, pair)
        weight = softmax(-0.5 * (self.schedule_d[index] / length)**2, axis=1)
        nominal = self.nominal[test]
        output = {
            "Uncalibrated": nominal,
            BASELINE: offset[test],
            "Clock + discrepancy": combined[test],
            "Clock-slope ridge": offset[test] + (self.slope[test] - self.slope[pair].mean()) * clock,
            "Kernel residual": nominal + weight @ residual,
        }
        schedule_cov = shared + KERNEL**2 * schedule
        phase_cov = shared + 0.5 * KERNEL**2 * (schedule + phase)
        schedule_update, schedule_evidence = condition_residual(schedule_cov, residual, pair, test)
        phase_update, phase_evidence = condition_residual(phase_cov, residual, pair, test)
        output["Schedule GP"] = nominal + schedule_update
        output[PHASE_GP] = nominal + phase_update

        nominal_evidence = -0.5 * (residual @ residual / NOISE**2 + len(pair) * np.log(NOISE**2))
        offset_cov = np.full_like(shared, INTERCEPT**2)
        offset_update, offset_evidence = condition_residual(offset_cov, residual, pair, test)
        updates = np.vstack([np.zeros_like(nominal), offset_update, phase_update])
        evidences = np.array([nominal_evidence, offset_evidence, phase_evidence])
        posterior = softmax(evidences)
        output[EVIDENCE_MODEL] = nominal + posterior @ updates
        output["Equal-weight mixture"] = nominal + updates.mean(axis=0)
        schedule_updates = np.vstack([updates[:2], schedule_update])
        output["Evidence-weighted schedule"] = nominal + softmax(
            [nominal_evidence, offset_evidence, schedule_evidence]
        ) @ schedule_updates
        output["Evidence without nominal"] = nominal + softmax(evidences[1:]) @ updates[1:]

        if classical_ml:
            for name, model in (
                ("Residual SVR", SVR(C=INTERCEPT, epsilon=NOISE, gamma=1.0 / self.tabular.shape[1])),
                ("Residual Extra Trees", ExtraTreesRegressor(n_estimators=128, max_features=1.0, random_state=0)),
            ):
                model.fit(self.tabular[pair], residual)
                output[name] = nominal + model.predict(self.tabular[test])
        if tabpfn is not None:
            if np.ptp(revealed[pair]) < 1e-10:
                output["TabPFN v2"] = np.full(len(test), revealed[pair[0]])
            else:
                tabpfn.fit(self.tabular[pair], revealed[pair])
                output["TabPFN v2"] = tabpfn.predict(self.tabular[test])
            if np.ptp(residual) < 1e-10:
                output["Residual TabPFN v2"] = nominal + residual[0]
            else:
                tabpfn.fit(self.tabular[pair], residual)
                output["Residual TabPFN v2"] = nominal + tabpfn.predict(self.tabular[test])
        return output, posterior

    def selected(self, test):
        eligible = ~np.isin(np.asarray(self.pairs), test).any(axis=1)
        return self.pairs[np.argmax(np.where(eligible, self.rank, -np.inf))]


def validation_series():
    groups = defaultdict(list)
    for case in load():
        if case["kind"] == "Tensile marker":
            groups[("Benchmark AA6082", case["source"])].append(dict(case,
                temperature_c=case["final_temperature_c"], time_h=case["final_time_h"],
                storage_h=case["room_temperature_storage_h"], alloy="AA6082"))
    for case in read_csv("external_zheng.csv"):
        groups[("External AA6082", EXTERNAL)].append(dict(case, time_h=float(case["soak_min"]) / 60,
            storage_h=0, alloy="AA6082"))
    for case in read_csv("few_shot_external.csv"):
        groups[(case["cohort"], case["series"])].append(case)
    return groups


def metrics(records):
    groups = defaultdict(list)
    for record in records:
        for scope in ("Pooled", record["series"]):
            key = record["cohort"], record["protocol"], scope, record["model"]
            groups[key].append(float(record["prediction_mpa"]) - float(record["observed_mpa"]))
    for (cohort, protocol, scope, model), values in groups.items():
        errors = np.asarray(values)
        yield dict(cohort=cohort, protocol=protocol, scope=scope, model=model, n=len(errors),
            mae=np.mean(np.abs(errors)), rmse=np.sqrt(np.mean(errors**2)), bias=np.mean(errors))


def main(checkpoint):
    tabpfn = None
    if checkpoint:
        import torch
        from tabpfn import TabPFNRegressor

        torch.set_num_threads(4)
        tabpfn = TabPFNRegressor(n_estimators=4, model_path=checkpoint, device="cpu", random_state=0)

    records, audits, sensitivity, weights = [], [], [], []
    for (cohort, source), rows in validation_series().items():
        print(f"Evaluating {cohort}: {source} ({len(rows)} conditions)", flush=True)
        series = TransferSeries(rows)
        if cohort != "External AA6082":
            folds = [("Condition holdout", np.array([i])) for i in range(len(rows))]
        else:
            folds = []
        temperatures = np.unique(series.temperature)
        if len(temperatures) > 1:
            folds.extend(("Temperature holdout", np.flatnonzero(series.temperature == temp)) for temp in temperatures)
        for protocol, test in folds:
            pair = series.selected(test)
            common = dict(cohort=cohort, series=source, protocol=protocol,
                first_reference=series.ids[pair[0]], second_reference=series.ids[pair[1]])
            values, posterior = series.fit(pair, test, tabpfn, classical_ml=True)
            weights.append(dict(**common, partition=series.ids[test[0]] if protocol == "Condition holdout"
                else series.temperature[test[0]], n=len(test), nominal_weight=posterior[0],
                offset_weight=posterior[1], phase_weight=posterior[2]))
            for model, predicted in values.items():
                records.extend(dict(**common, model=model, condition_id=series.ids[i],
                     temperature_c=series.temperature[i], time_h=series.time[i],
                     observed_mpa=series.observed[i], prediction_mpa=yhat)
                     for i, yhat in zip(test, predicted, strict=True))
            if protocol != "Temperature holdout":
                continue
            common["withheld_temperature_c"] = series.temperature[test[0]]
            for length in (0.5, 1.0, 2.0):
                values, _ = series.fit(pair, test, length=length)
                sensitivity.append(dict(**common, length_multiplier=length, n=len(test),
                    **{key: np.mean(np.abs(values[key] - series.observed[test]))
                       for key in ("Kernel residual", "Schedule GP", PHASE_GP, EVIDENCE_MODEL)}))
            for candidate in combinations(sorted(set(range(len(rows))) - set(test)), 2):
                values, posterior = series.fit(candidate, test)
                row = {**common, "first_reference": series.ids[candidate[0]],
                    "second_reference": series.ids[candidate[1]], "n": len(test),
                    "nominal_weight":posterior[0], "offset_weight":posterior[1], "phase_weight":posterior[2]}
                row.update({key: np.mean(np.abs(value - series.observed[test])) for key, value in values.items()})
                audits.append(row)

    save("few_shot_predictions", records)
    save("few_shot_metrics", list(metrics(records)))
    save("few_shot_pair_audit", audits)
    save("few_shot_length_sensitivity", sensitivity)
    save("few_shot_model_weights", weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Official tabpfn-v2-regressor.ckpt path")
    main(parser.parse_args().checkpoint)
