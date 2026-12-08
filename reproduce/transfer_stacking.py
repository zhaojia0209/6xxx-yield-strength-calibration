"""Nested, publication-held-out optimization of two-reference strength transfer."""

from collections import defaultdict
from itertools import product
import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from design_transfer import NOISE, RESULTS, save
from process_validation import read_csv


MODEL = "Study-validated residual stacking"
GATED_MODEL = "Reference-gated stacking"
FIXED_GATING = "Fixed gated mixture"
EXPERTS = ("Uncalibrated", "Offset", "Clock + discrepancy", "Phase-informed GP", "Residual SVR")
TEMPLATE = np.array([
    [1., 0., 0., 0., 0.],
    [0., 1., 0., 0., 0.],
    [0., 0., .5, .5, 0.],
])
STRENGTH_SCALES = (8., 16., 32.)
CONTRAST_SCALES = (.25, .5, 1., 2.)
PENALTIES = (1., 10., 100.)


def observations():
    rows = read_csv("results/few_shot_predictions.csv")
    by_target = defaultdict(dict)
    nominal = {}
    for row in rows:
        scenario = row["cohort"], row["series"]
        identifier = row["condition_id"]
        by_target[(*scenario, row["protocol"], identifier)][row["model"]] = row
        if row["model"] == "Uncalibrated":
            nominal[*scenario, identifier] = float(row["observed_mpa"]) - float(row["prediction_mpa"])
    examples = []
    for (cohort, series, protocol, identifier), estimates in by_target.items():
        if (cohort, protocol) == ("Post-peak AA6082", "Condition holdout"):
            continue
        base = estimates["Uncalibrated"]
        pair = base["first_reference"], base["second_reference"]
        if identifier in pair or len(set(pair)) != 2:
            raise ValueError(f"Invalid reference pair for {identifier}.")
        first, second = (nominal[cohort, series, reference] for reference in pair)
        publication = series if cohort == "Benchmark AA6082" else cohort
        examples.append(dict(cohort=cohort, series=series, publication=publication, protocol=protocol,
            condition_id=identifier, first_reference=pair[0], second_reference=pair[1],
            reference_rms=np.hypot(first, second)/np.sqrt(2.0),
            relative_contrast=abs(second-first)/np.hypot(np.sqrt(2)*NOISE, (first+second)/2),
            observed_mpa=float(base["observed_mpa"]),
            estimates={name:float(row["prediction_mpa"]) for name,row in estimates.items()}))
    return examples


def gates(rms, contrast, strength_scale, contrast_scale):
    nominal = np.exp(-.5 * (rms/strength_scale)**2)
    offset = (1.0 - nominal) * np.exp(-.5 * (contrast/contrast_scale)**2)
    return np.column_stack([nominal, offset, 1.0 - nominal - offset])


def source_weights(publication, protocol):
    groups = np.unique(publication)
    weights = np.zeros(len(publication))
    for group in groups:
        study = publication == group
        held_out_types = np.unique(protocol[study])
        for kind in held_out_types:
            member = study & (protocol == kind)
            weights[member] = 1.0/(len(groups)*len(held_out_types)*np.count_nonzero(member))
    return weights


def stacked_fit(design, y, importance, prior, penalty):
    """Fit nonnegative expert weights, with each row constrained to sum to one."""
    m, n = prior.shape
    target = prior.ravel()
    normalization = np.kron(np.eye(m), np.ones((1,n)))

    def objective(weights):
        residual = design @ weights - y
        scale = np.hypot(residual, 1.)
        shift = weights-target
        loss = importance @ (scale - 1.) + penalty * (shift @ shift)
        gradient = design.T @ (importance*residual/scale) + 2.0*penalty*shift
        return loss,gradient

    outcome = minimize(objective, target, jac=True, method="SLSQP",
        bounds=Bounds(np.zeros(m*n), np.ones(m*n)),
        constraints=LinearConstraint(normalization, np.ones(m), np.ones(m)),
        options={"ftol":1e-9, "maxiter":300})
    if not outcome.success or not np.allclose(normalization@outcome.x, 1.):
        raise RuntimeError(f"Stacking weight fit failed: {outcome.message}")
    return outcome.x.reshape(prior.shape)


def main():
    rows = observations()
    publication = np.array([row["publication"] for row in rows])
    protocol = np.array([row["protocol"] for row in rows])
    y = np.array([row["observed_mpa"] for row in rows])
    estimates = np.array([[row["estimates"][key] for key in EXPERTS] for row in rows])
    studies = np.unique(publication)
    if len(studies)<3:
        raise ValueError("Nested validation needs at least three source groups.")
    rms = np.array([row["reference_rms"] for row in rows])
    contrast = np.array([row["relative_contrast"] for row in rows])
    mode_gates = {key:gates(rms, contrast, *key) for key in product(STRENGTH_SCALES,CONTRAST_SCALES)}
    designs = {key:(gate[:,:,None]*estimates[:,None,:]).reshape(len(rows),-1)
               for key,gate in mode_gates.items()}
    global_prior = TEMPLATE.mean(axis=0, keepdims=True)
    fitted = {}
    summary, configurations, weighted_predictions, source_comparison = [], [], [], []

    for test_study in studies:
        test = publication == test_study
        development = ~test
        other = studies[studies!=test_study]
        test_weights=source_weights(publication[test],protocol[test])
        for model in rows[0]["estimates"]:
            prediction=np.array([rows[idx]["estimates"][model] for idx in np.flatnonzero(test)])
            source_comparison.append(dict(publication=test_study,model=model,
                n=int(test.sum()),mae=test_weights@np.abs(prediction-y[test])))
        scores = defaultdict(list)
        for validation_study in other:
            inner_train = development & (publication!=validation_study)
            inner_test = publication==validation_study
            train_weights = source_weights(publication[inner_train], protocol[inner_train])
            validation_weights = source_weights(publication[inner_test], protocol[inner_test])
            excluded = tuple(sorted((test_study,validation_study)))
            for (strength_scale, contrast_scale), design in designs.items():
                for penalty in PENALTIES:
                    config = strength_scale, contrast_scale, penalty
                    key = excluded, config
                    if key not in fitted:
                        fitted[key] = stacked_fit(design[inner_train],y[inner_train],train_weights,TEMPLATE,penalty)
                    forecast = design[inner_test]@fitted[key].ravel()
                    scores[(GATED_MODEL,config)].append(validation_weights@np.abs(forecast-y[inner_test]))
                fixed = design[inner_test]@TEMPLATE.ravel()
                scores[(FIXED_GATING,(strength_scale,contrast_scale,0.))].append(
                    validation_weights@np.abs(fixed-y[inner_test]))
            for penalty in PENALTIES:
                config = 0., 0., penalty
                key = excluded, config
                if key not in fitted:
                    fitted[key] = stacked_fit(
                        estimates[inner_train],y[inner_train],train_weights,global_prior,penalty
                    )
                forecast = estimates[inner_test]@fitted[key].ravel()
                scores[(MODEL,config)].append(validation_weights@np.abs(forecast-y[inner_test]))

        train_weights = source_weights(publication[development],protocol[development])
        for model in (MODEL,GATED_MODEL,FIXED_GATING):
            ordered = [(float(np.mean(values)),config) for (name,config),values in scores.items() if name==model]
            inner_mae,(strength_scale,contrast_scale,penalty) = min(
                ordered,key=lambda item:(item[0], -item[1][2], item[1][0],item[1][1])
            )
            config = dict(publication=test_study, model=model, strength_scale_mpa=strength_scale,
                          contrast_scale=contrast_scale, penalty=penalty, inner_study_mae=inner_mae,
                          training_sources=len(other), excluded_source=test_study,
                          training_source_ids=" | ".join(other))
            configurations.append(config)
            if model==MODEL:
                weights = stacked_fit(estimates[development],y[development],train_weights,global_prior,penalty)
                target_weights = np.repeat(weights,len(y[test]),axis=0)
            else:
                design = designs[strength_scale,contrast_scale]
                weights = TEMPLATE if model==FIXED_GATING else stacked_fit(
                    design[development],y[development],train_weights,TEMPLATE,penalty
                )
                target_weights = mode_gates[strength_scale,contrast_scale][test]@weights
            forecast = np.sum(estimates[test]*target_weights,axis=1)
            mae=test_weights@np.abs(forecast-y[test])
            summary.append(dict(**config,n=int(test.sum()),mae=mae))
            source_comparison.append(dict(publication=test_study,model=model,n=int(test.sum()),mae=mae))
            for idx,value,weights_at_target in zip(np.flatnonzero(test),forecast,target_weights,strict=True):
                row = {k:v for k,v in rows[idx].items() if k!="estimates"}
                weighted_predictions.append(dict(**row,model=model,prediction_mpa=value,
                    **{f"weight_{j+1}":weight for j,weight in enumerate(weights_at_target)}))
        print("Held-out source:",test_study,flush=True)

    metrics = defaultdict(list)
    for row in rows:
        for model,prediction in row["estimates"].items():
            error=prediction-row["observed_mpa"]
            metrics[row["cohort"],row["protocol"],model].append(error)
    for row in weighted_predictions:
        metrics[row["cohort"],row["protocol"],row["model"]].append(row["prediction_mpa"]-row["observed_mpa"])
    records=[]
    for (cohort,kind,model),values in metrics.items():
        residuals=np.asarray(values)
        records.append(dict(cohort=cohort,protocol=kind,model=model,n=len(values),
            mae=np.mean(np.abs(residuals)),rmse=np.sqrt(np.mean(residuals**2)),bias=np.mean(residuals)))
    save("stacking_metrics",records)
    save("stacking_predictions",weighted_predictions)
    save("stacking_selection",configurations)
    save("stacking_source_holdouts",summary)
    save("stacking_source_comparison",source_comparison)
    scenario_means=defaultdict(list)
    source_means=defaultdict(list)
    for row in records:
        scenario_means[row["model"]].append(row["mae"])
    for row in source_comparison:
        source_means[row["model"]].append(row["mae"])
    save("stacking_macro_metrics",[dict(model=model,n_scenarios=len(values),scenario_macro_mae=np.mean(values),
            n_sources=len(source_means[model]),source_macro_mae=np.mean(source_means[model]))
        for model,values in scenario_means.items()])

    # A deployment model uses all published studies. Its weights are separate from the
    # fold-specific predictions above, which each exclude the target publication.
    deployment_loss={}
    for penalty in PENALTIES:
        errors=[]
        for study in studies:
            test=publication==study
            train=~test
            importance=source_weights(publication[train],protocol[train])
            weights=stacked_fit(estimates[train],y[train],importance,global_prior,penalty)
            local=source_weights(publication[test],protocol[test])
            errors.append(local@np.abs(estimates[test]@weights.ravel()-y[test]))
        deployment_loss[penalty]=float(np.mean(errors))
    penalty=min(PENALTIES,key=lambda item:(deployment_loss[item],-item))
    weights=stacked_fit(estimates,y,source_weights(publication,protocol),global_prior,penalty)
    with (RESULTS/"stacking_model.json").open("w",encoding="utf-8") as output:
        json.dump(dict(model=MODEL,experts=EXPERTS,weights=weights.ravel().tolist(),
                       penalty=penalty,development_source_count=len(studies)),output,indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
