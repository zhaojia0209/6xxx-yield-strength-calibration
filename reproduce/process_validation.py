"""Audit all eligible tensile reference pairs and transfer the model through paint bake."""

import csv
from collections import defaultdict

import numpy as np

from design_transfer import GRID, NOISE, ROOT, calibrate, gaussian_fit, load, save
from external_validation import PREDICTIVE_VARIANCE, STRENGTH_SPAN, prepare_design
from grohmann import PHASES, SSS, STRENGTH_EXPONENTS, STRENGTH_WEIGHTS_MPA, integrate, yield_strength


EXTERNAL = "Zheng short-time sheet"
PAINT_BAKE_AXES = {210: (52.5, 733.5), 220: (55.5, 732), 240: (1056.5, 1738.5)}
THRESHOLD = 300


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def all_pairs(zheng):
    sources = defaultdict(list)
    for row in load():
        if row["kind"] == "Tensile marker":
            sources[row["source"]].append(row)
    sources[EXTERNAL] = [dict(row, final_temperature_c=row["temperature_c"],
                              final_time_h=float(row["soak_min"]) / 60, room_temperature_storage_h=0)
                         for row in zheng]
    detailed, summary = [], []
    for source, rows in sources.items():
        temperatures, times, storage, observed = np.array([[float(row[k]) for row in rows] for k in (
            "final_temperature_c", "final_time_h", "room_temperature_storage_h", "ys_mpa",
        )])
        isotherms = np.unique(temperatures)
        if len(isotherms) < 2:
            continue
        curves, covariance, prior, pairs, scores = prepare_design(temperatures, times, storage)
        for temp in isotherms:
            targets = np.flatnonzero(temperatures == temp)
            eligible = [index for index, (a, b) in enumerate(pairs) if temp not in temperatures[[a, b]]]
            pv = max(eligible, key=lambda i: scores[PREDICTIVE_VARIANCE][i])
            span = max(eligible, key=lambda i: scores[STRENGTH_SPAN][i])
            rows_for_fold = []
            for index in eligible:
                a, b = pairs[index]
                revealed = np.full_like(observed, np.nan)
                revealed[[a, b]] = observed[[a, b]]
                offset, _, _ = calibrate(curves, revealed, (a, b), prior, NOISE)
                combined, _ = gaussian_fit(curves, revealed, (a, b), prior, covariance, NOISE)
                y = observed[targets]
                rows_for_fold.append(dict(
                    source=source, withheld_temperature_c=int(temp), target_count=len(y),
                    first_reference=rows[a]["condition_id"], second_reference=rows[b]["condition_id"],
                    reference_temperature_span_c=abs(temperatures[a] - temperatures[b]),
                    predictive_variance_choice=index == pv, nominal_strength_span_choice=index == span,
                    offset_mae=np.mean(np.abs(offset[targets] - y)),
                    combined_mae=np.mean(np.abs(combined[targets] - y)),
                ))
            detailed.extend(rows_for_fold)
            offset_mae = np.array([item["offset_mae"] for item in rows_for_fold])
            combined_mae = np.array([item["combined_mae"] for item in rows_for_fold])
            q25, median, q75 = np.percentile(combined_mae, [25, 50, 75])
            pvs_mae = rows_for_fold[eligible.index(pv)]["combined_mae"]
            span_mae = rows_for_fold[eligible.index(span)]["combined_mae"]
            summary.append(dict(
                source=source, withheld_temperature_c=int(temp), target_count=len(targets),
                pair_count=len(eligible), offset_pair_median=np.median(offset_mae),
                combined_pair_q25=q25, combined_pair_median=median, combined_pair_q75=q75,
                combined_beats_offset_count=int(np.sum(combined_mae < offset_mae - 1e-8)),
                pv_combined_mae=pvs_mae, strength_span_combined_mae=span_mae,
                pv_combined_rank=1 + int(np.sum(combined_mae < pvs_mae - 1e-8)),
                strength_span_combined_rank=1 + int(np.sum(combined_mae < span_mae - 1e-8)),
            ))
    return detailed, summary


def paint_bake(zheng):
    pairs = read_csv("results/external_pairs.csv")
    fixed = next(row for row in pairs if row["extra_warmup_min"] == "0" and row["protocol"] == "Fixed pair"
                 and row["strategy"] == PREDICTIVE_VARIANCE)
    preaging = {row["condition_id"]: row for row in zheng}
    residuals = []
    for ref in (fixed["first_reference"], fixed["second_reference"]):
        row = preaging[ref]
        state = integrate(float(row["temperature_c"]), [float(row["soak_min"]) / 60], SSS)[-1]
        residuals.append(float(row["ys_mpa"]) - yield_strength(state))
    offset = float(np.mean(residuals))
    details = []
    for row in read_csv("zheng_paint_bake.csv"):
        pre_temp, soak = int(row["pre_age_c"]), int(row["soak_min"])
        bake_temp, bake_time = int(row["bake_temperature_c"]), int(row["bake_soak_min"]) / 60
        y350, y50 = PAINT_BAKE_AXES[pre_temp]
        y_after = round(350 - 300 * (float(row["after_y_px"]) - y350) / (y50 - y350))
        y_before = (round(350 - 300 * (float(row["before_y_px"]) - y350) / (y50 - y350))
                    if row["before_y_px"] else None)
        before = integrate(pre_temp, [soak / 60], SSS)[-1]
        after = integrate(bake_temp, [bake_time], before)[-1]
        reset = integrate(bake_temp, [bake_time], SSS)[-1]
        delta_terms = STRENGTH_WEIGHTS_MPA * (after[2:5] ** STRENGTH_EXPONENTS - before[2:5] ** STRENGTH_EXPONENTS)
        y0, y1 = float(yield_strength(before)), float(yield_strength(after))
        predicted_increment = y1 - y0
        assert np.isclose(predicted_increment, delta_terms.sum(), atol=1e-9)
        details.append(dict(
            condition_id=row["condition_id"], pre_age_c=pre_temp, soak_min=soak,
            observed_before_mpa=y_before, observed_after_mpa=y_after, uncalibrated_before_mpa=y0,
            carried_after_mpa=y1, reset_after_mpa=float(yield_strength(reset)),
            carried_with_offset_after_mpa=y1 + offset, offset_mpa=offset,
            observed_increment_mpa=None if y_before is None else y_after - y_before,
            modeled_increment_mpa=predicted_increment, gp_increment_mpa=delta_terms[0],
            beta_double_prime_increment_mpa=delta_terms[1], beta_prime_increment_mpa=delta_terms[2],
            **{f"before_{phase}": value for phase, value in zip(PHASES, before, strict=True)},
            **{f"after_{phase}": value for phase, value in zip(PHASES, after, strict=True)},
        ))
    summary = []
    for scope, rows in [("All", details)] + [(str(t), [r for r in details if r["pre_age_c"] == t]) for t in PAINT_BAKE_AXES]:
        observed = np.array([r["observed_after_mpa"] for r in rows])
        for key in ("reset_after_mpa", "carried_after_mpa", "carried_with_offset_after_mpa"):
            forecast = np.array([r[key] for r in rows])
            residual = forecast - observed
            summary.append(dict(scope=scope, comparison=key, count=len(rows), mae=np.mean(abs(residual)),
                                rmse=np.sqrt(np.mean(residual**2)), bias=np.mean(residual),
                                observed_positive=int(np.sum(observed >= THRESHOLD)),
                                false_passes=int(np.sum((forecast >= THRESHOLD) & (observed < THRESHOLD))),
                                false_rejects=int(np.sum((forecast < THRESHOLD) & (observed >= THRESHOLD)))))
        paired = [r for r in rows if r["observed_increment_mpa"] is not None]
        errors = np.array([r["modeled_increment_mpa"] - r["observed_increment_mpa"] for r in paired])
        summary.append(dict(scope=scope, comparison="modeled_increment_mpa", count=len(paired),
                            mae=np.mean(abs(errors)), rmse=np.sqrt(np.mean(errors**2)), bias=np.mean(errors),
                            observed_positive=int(sum(r["observed_increment_mpa"] > 0 for r in paired)),
                            false_passes="", false_rejects=""))
    return details, summary


def main():
    zheng = read_csv("external_zheng.csv")
    pairs, folds = all_pairs(zheng)
    stages, stage_metrics = paint_bake(zheng)
    save("pair_audit", pairs)
    save("pair_audit_folds", folds)
    save("paint_bake_predictions", stages)
    save("paint_bake_metrics", stage_metrics)


if __name__ == "__main__":
    main()
