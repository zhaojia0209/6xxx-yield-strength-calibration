"""Nested grouped classical benchmarks and temperature-window attention for 6xxx DSC."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoLars, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


HERE = Path(__file__).resolve().parent
EDGES = (50, 130, 200, 230, 270, 330, 400, 582)
WINDOWS = ("50–130", "130–200", "200–230", "230–270", "270–330", "330–400", "400–580")
CLASSIC = ("Mean", "Ridge", "LASSO", "PLS", "RBF-SVR", "Random forest")
NEURAL = ("MLP residual", "CNN + mean", "CNN + attention", "CNN + phase attention")
SEEDS = (19, 53, 97)
ANCHORS = {
    "AA6016": "6016_W",
    "AA6061": "6061_NA_22d",
    "AA6063": "6063_NA_22d",
    "AA6082": "6082_W",
}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def classical_models():
    return {
        "Mean": (DummyRegressor(), {}),
        "Ridge": (Ridge(), {"alpha": (.1, 1, 10, 100, 1000)}),
        "LASSO": (LassoLars(max_iter=350), {"alpha": (.0008, .003, .012, .048, .12)}),
        "PLS": (PLSRegression(scale=False, max_iter=1000), {"n_components": (2,4,6,8)}),
        "RBF-SVR": (SVR(epsilon=.08), {"C": (1., 8., 32.), "gamma": (.00025, .001, .004)}),
        "Random forest": (RandomForestRegressor(n_estimators=128, random_state=6082, n_jobs=1),
                          {"min_samples_leaf": (1, 3), "max_features": (.25, .7)}),
    }


def model_with_scale(model):
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), model), transformer=StandardScaler())


def leave_alloy_out(alloy):
    return [(np.flatnonzero(alloy != name), np.flatnonzero(alloy == name)) for name in sorted(set(alloy))]


def classical_fit(name, x, y, alloy, cross_alloy):
    model, grid = classical_models()[name]
    wrapped = model_with_scale(model)
    if not grid:
        return wrapped.fit(x, y), {}
    key = wrapped.regressor.steps[-1][0]
    params = {f"regressor__{key}__{param}": values for param, values in grid.items()}
    inner = leave_alloy_out(alloy) if cross_alloy else list(StratifiedKFold(3, shuffle=True, random_state=867).split(x, alloy))
    search = GridSearchCV(wrapped, params, scoring="neg_mean_absolute_error", cv=inner, n_jobs=1, error_score="raise")
    search.fit(x, y)
    short = {k.rsplit("__",1)[1]: v for k,v in search.best_params_.items()}
    return search.best_estimator_, short


@dataclass
class ThermogramScale:
    mean: np.ndarray
    spread: np.ndarray

    @staticmethod
    def channels(x):
        difference = np.diff(x, axis=1, prepend=x[:, :1])
        return np.stack((x, difference), axis=1)

    @classmethod
    def fit(cls, x):
        data = cls.channels(x)
        mean = data.mean(axis=(0, 2), keepdims=True)
        spread = data.std(axis=(0, 2), keepdims=True)
        if (spread <= 0).any():
            raise ValueError("Degenerate DSC training channel")
        return cls(mean, spread)

    def transform(self, x):
        return ((self.channels(x)-self.mean)/self.spread).astype(np.float32)


def neural_model(name, temperature):
    import torch
    from torch import nn

    class ResidualNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = name == NEURAL[0]
            if self.dense:
                self.regressor = nn.Sequential(nn.AdaptiveAvgPool1d(48), nn.Flatten(), nn.Linear(96, 24),
                                               nn.GELU(), nn.Dropout(.15), nn.Linear(24, 1))
                return
            self.encoder = nn.Sequential(nn.Conv1d(2, 8, 7, padding=3), nn.GELU(),
                                         nn.Conv1d(8, 12, 7, padding=3), nn.GELU())
            self.slices = [(int(np.searchsorted(temperature, lo)), int(np.searchsorted(temperature, hi)))
                           for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True)]
            pos = (np.array(EDGES[1:]) + np.array(EDGES[:-1]))/2
            self.register_buffer("position", torch.tensor((pos - pos.mean()) / pos.std(), dtype=torch.float32))
            prior = np.zeros(len(WINDOWS), dtype=np.float32)
            if name == NEURAL[3]:
                prior[3] = np.log(2)
            self.register_buffer("prior", torch.from_numpy(prior))
            self.token = nn.Sequential(nn.Linear(25, 12), nn.GELU())
            self.attention = nn.Sequential(nn.Linear(12, 8), nn.Tanh(), nn.Linear(8, 1, bias=False))
            self.regressor = nn.Sequential(nn.Linear(12, 12), nn.GELU(), nn.Dropout(.15), nn.Linear(12, 1))

        def forward(self, x):
            if self.dense:
                return self.regressor(x).squeeze(-1), None
            h = self.encoder(x)
            pooled = torch.stack([torch.cat((h[:, :, a:b].mean(-1), h[:, :, a:b].amax(-1)), dim=1)
                                  for a,b in self.slices], dim=1)
            position = self.position.expand(x.shape[0], -1).unsqueeze(-1)
            tokens = self.token(torch.cat((pooled,position),dim=-1))
            logits = self.attention(tokens).squeeze(-1)
            if name == NEURAL[1]:
                logits = torch.zeros_like(logits)
            attention = torch.softmax(logits + self.prior, dim=1)
            return self.regressor((tokens * attention.unsqueeze(-1)).sum(dim=1)).squeeze(-1), attention

    return ResidualNetwork()


def tensor(x):
    import torch
    return torch.as_tensor(x, dtype=torch.float32)


def train_neural(name, temperature, x, residual, seed, epochs, validation=None):
    import torch
    torch.manual_seed(seed)
    model = neural_model(name, temperature)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.02)
    xt, truth = tensor(x), tensor(residual)
    best = np.inf
    chosen = epochs
    stale = 0
    for epoch in range(1, epochs+1):
        model.train()
        optimizer.zero_grad()
        prediction,_ = model(xt)
        loss = torch.nn.functional.smooth_l1_loss(prediction, truth, beta=.2)
        loss.backward()
        optimizer.step()
        if validation is None:
            continue
        model.eval()
        with torch.no_grad():
            score = torch.mean(torch.abs(model(validation[0])[0]-validation[1])).item()
        if score < best - 1e-4:
            best, chosen, stale = score, epoch, 0
        else:
            stale += 1
        if stale >= 18:
            break
    model.eval()
    return model, chosen


def predict_net(network, scaler, x):
    import torch
    with torch.no_grad():
        p, weights = network(tensor(scaler.transform(x)))
    return p.numpy(force=True), None if weights is None else weights.numpy(force=True)


def deep_one_fold(name, temperature, x, y, alloy, test, ridge_alpha, ridge_full, cross_alloy):
    scale = ThermogramScale.fit(x)
    residual = y - ridge_full.predict(x)
    amplitude = max(float(np.std(residual)), 1.0)
    predictions, weights, refits = [], [], []
    blocked = leave_alloy_out(alloy)
    for index,seed in enumerate(SEEDS):
        if cross_alloy:
            train,val = blocked[index % len(blocked)]
        else:
            train,val = next(StratifiedShuffleSplit(n_splits=1, test_size=.26, random_state=seed).split(x, alloy))
        inner_base = model_with_scale(Ridge(alpha=ridge_alpha)).fit(x[train], y[train])
        small_scale = ThermogramScale.fit(x[train])
        small_residual = y[train] - inner_base.predict(x[train])
        inner_amp = max(float(np.std(small_residual)), 1.0)
        val_residual = (y[val]-inner_base.predict(x[val]))/inner_amp
        criterion = (tensor(small_scale.transform(x[val])), tensor(val_residual))
        _, chosen = train_neural(name,temperature,small_scale.transform(x[train]),small_residual/inner_amp,
                                seed,70,criterion)
        model,_ = train_neural(name,temperature,scale.transform(x),residual/amplitude,seed,chosen)
        output, w = predict_net(model,scale,test)
        predictions.append(output*amplitude)
        if w is not None:
            weights.append(w)
        refits.append((model,chosen))
    base_prediction = ridge_full.predict(test)
    mean = base_prediction + np.mean(predictions,axis=0)
    w = np.mean(weights,axis=0) if weights else None
    return mean,w,refits,scale,amplitude


def summarize(predictions, out):
    order = list(dict.fromkeys((r["protocol"],r["model"]) for r in predictions))
    metrics = []
    for protocol, model in order:
        data = [r for r in predictions if r["protocol"] == protocol and r["model"] == model]
        for alloy in ("all", "AA6016", "AA6061", "AA6063", "AA6082"):
            subset = data if alloy == "all" else [r for r in data if r["alloy"] == alloy]
            observed = np.array([r["observed_ys_mpa"] for r in subset])
            predicted = np.array([r["predicted_ys_mpa"] for r in subset])
            metrics.append({"protocol":protocol,"model":model,"alloy":alloy,"n_conditions":len(subset),
                            "mae_mpa":mean_absolute_error(observed,predicted),
                            "rmse_mpa":np.sqrt(np.mean((predicted-observed)**2)),"r2":r2_score(observed,predicted)})
    write(out / "dsc_metrics.csv", metrics)


def paired_bootstrap(predictions):
    rng = np.random.default_rng(6082)
    result = []
    for protocol in dict.fromkeys(r["protocol"] for r in predictions):
        baseline = {r["condition_id"]:r for r in predictions if r["protocol"]==protocol and r["model"]==NEURAL[1]}
        if not baseline:
            continue
        for model in (NEURAL[2], NEURAL[3], "Ridge"):
            comparison = {r["condition_id"]:r for r in predictions if r["protocol"]==protocol and r["model"]==model}
            deltas=[]
            for alloy in sorted({r["alloy"] for r in baseline.values()}):
                delta=[]
                for key,r in baseline.items():
                    if r["alloy"] == alloy:
                        y = r["observed_ys_mpa"]
                        delta.append(abs(comparison[key]["predicted_ys_mpa"]-y)-abs(r["predicted_ys_mpa"]-y))
                deltas.append(np.array(delta))
            resampled = np.column_stack([rng.choice(delta,(3000,len(delta)),replace=True) for delta in deltas]).mean(axis=1)
            lo,hi=np.percentile(resampled,(2.5,97.5))
            result.append({"protocol":protocol,"comparator":model,"reference":NEURAL[1],
                           "delta_mae_mpa":np.concatenate(deltas).mean(),"conditional_bootstrap_p025":lo,
                           "conditional_bootstrap_p975":hi})
    return result


def run(data, out, version, use_neural, anchor):
    if use_neural:
        import torch
        torch.set_num_threads(1)
    records = csv_rows(data / "dsc_conditions.csv")
    with np.load(data / "dsc_curves.npz") as samples:
        x = samples[version]
        temp = samples["temperature"]
    y = np.array([float(r["ys_mpa"]) for r in records])
    alloys = np.array([r["alloy"] for r in records])
    reference = np.zeros(len(y))
    if anchor:
        index = {r["condition_id"]:i for i,r in enumerate(records)}
        reference_idx = np.array([index[ANCHORS[k]] for k in alloys])
        mask = np.arange(len(y)) != reference_idx
        reference = y[reference_idx][mask]
        x = (x - x[reference_idx])[mask]
        y = y[mask] - reference
        records = [r for r,keep in zip(records,mask,strict=True) if keep]
        alloys = alloys[mask]
        protocols = (("one_anchor_differential", leave_alloy_out(alloys)),)
    else:
        within = list(StratifiedKFold(5,shuffle=True,random_state=2026).split(x,alloys))
        protocols = (("condition_holdout",within),("alloy_holdout",leave_alloy_out(alloys)))
    predictions, conf, attention, masks = [], [], [], []
    for protocol,folds in protocols:
        cross_alloy = protocol != "condition_holdout"
        for fold,(train,test) in enumerate(folds,1):
            print(version,protocol,fold,flush=True)
            assert not set(train).intersection(test)
            outputs = {}
            for model in CLASSIC:
                estimator,selected = classical_fit(model,x[train],y[train],alloys[train],cross_alloy)
                conf.append({"protocol":protocol,"fold":fold,"model":model,"selection":str(selected)})
                outputs[model] = estimator.predict(x[test])
                if model == "Ridge":
                    ridge,ridge_alpha = estimator,selected["alpha"]
            if use_neural:
                for name in NEURAL:
                    print(" ",name,flush=True)
                    predicted,weights,nets,scaler,amp = deep_one_fold(name,temp,x[train],y[train],alloys[train],x[test],ridge_alpha,ridge,cross_alloy)
                    outputs[name]=predicted
                    conf.append({"protocol":protocol,"fold":fold,"model":name,
                                 "selection":str({"ridge":ridge_alpha,"epochs":[epochs for _,epochs in nets]})})
                    if weights is None:
                        continue
                    for j,label in enumerate(WINDOWS):
                        window = (temp>=EDGES[j]) & (temp<EDGES[j+1])
                        obscured = x[test].copy()
                        obscured[:,window] = x[train][:,window].mean(axis=0)
                        network = amp*np.mean([predict_net(net,scaler,obscured)[0] for net,_ in nets],axis=0)
                        changed = ridge.predict(obscured)+network
                        for i,k in enumerate(test):
                            common={"protocol":protocol,"fold":fold,"model":name,
                                    "condition_id":records[k]["condition_id"],"alloy":alloys[k],"window_c":label}
                            attention.append({**common,"weight":weights[i,j]})
                            masks.append({**common,"abs_error_change_mpa":abs(changed[i]-y[k])-abs(predicted[i]-y[k]),
                                          "prediction_change_mpa":changed[i]-predicted[i]})
            for name,values in outputs.items():
                for k,p in zip(test,values,strict=True):
                    predictions.append({"protocol":protocol,"fold":fold,"model":name,
                                        "condition_id":records[k]["condition_id"],"alloy":alloys[k],
                                        "observed_ys_mpa":y[k]+reference[k],"predicted_ys_mpa":p+reference[k]})
    out.mkdir(parents=True,exist_ok=True)
    write(out / "dsc_oof_predictions.csv", predictions)
    write(out / "dsc_model_selection.csv", conf)
    summarize(predictions,out)
    if attention:
        write(out / "dsc_attention.csv",attention)
        write(out / "dsc_window_occlusion.csv",masks)
        write(out / "dsc_attention_bootstrap.csv",paired_bootstrap(predictions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=HERE/"data")
    parser.add_argument("--out",type=Path,default=HERE/"results")
    parser.add_argument("--version",choices=("corrected","raw"),default="corrected")
    parser.add_argument("--classical-only",action="store_true")
    parser.add_argument("--anchor",action="store_true",help="Train and predict relative to one prespecified measured reference per alloy")
    args=parser.parse_args()
    run(args.data,args.out,args.version,not args.classical_only,args.anchor)
