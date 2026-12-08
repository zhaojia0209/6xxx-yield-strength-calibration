"""Retrospective same-target comparisons for selecting calibration tensile tests."""
from itertools import combinations
from pathlib import Path
import csv

import numpy as np
from scipy.special import logsumexp

from grohmann import SSS, integrate, yield_strength

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/"results"
GRID=np.linspace(-np.log(4),np.log(4),81)
BAND=np.log(2)
NOISE=8.


def load():
    with (ROOT/"cases.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(filename,records):
    with (RESULTS/f"{filename}.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def response(T,t,storage, *, previous_stage=None):
    f=np.empty((len(T),len(GRID)))
    for temp,delay in sorted(set(zip(T,storage,strict=True))):
        idx=np.flatnonzero((T==temp)&(storage==delay))
        initial=integrate(25,[delay],SSS)[-1] if delay else SSS
        if previous_stage is not None:
            previous_temp, previous_time = previous_stage
            initial = integrate(previous_temp, [previous_time], initial)[-1]
        sample=(t[idx,None]*np.exp(GRID)[None,:]).flatten()
        u,j=np.unique(np.round(sample,11),return_inverse=True)
        f[idx]=yield_strength(integrate(temp,u,initial))[j].reshape(len(idx),len(GRID))
    return f


def make_prior(scale):
    log=-.5*(GRID/scale)**2
    return np.exp(log-logsumexp(log))


def expected_shape_information(curves,pairs,noise,prior):
    # Invariant to a source-wide strength offset. A posterior mean integrates
    # all possible clock values, including multiple branches at one contrast.
    centered=curves-curves.mean(axis=0,keepdims=True)
    variance=np.mean((centered**2)@prior-(centered@prior)**2)
    scores=np.empty(len(pairs))
    for i,(a,b) in enumerate(pairs):
        contrast=curves[b]-curves[a]
        sd=np.sqrt(2)*noise
        z=np.linspace(contrast.min()-5*sd,contrast.max()+5*sd,161)
        likelihood=np.exp(-.5*((z[:,None]-contrast)/sd)**2)
        joint=likelihood*prior
        density=joint.sum(axis=1)
        weights=density/density.sum()
        post=joint/density[:,None]
        means=post@centered.T
        variance_after=np.mean(centered**2@prior - weights@means**2)
        scores[i]=variance-variance_after
    return scores


def calibrate(curves,y,pair,prior,noise):
    centered_obs=y[list(pair)]-y[list(pair)].mean()
    trial=curves[list(pair)]
    centered_fit=trial-trial.mean(axis=0)
    log_weight=np.log(prior)-.5*np.sum((centered_fit-centered_obs[:,None])**2,axis=0)/noise**2
    posterior=np.exp(log_weight-logsumexp(log_weight))
    baseline=curves[:,len(GRID)//2]
    shift=y[list(pair)].mean()-trial.mean(axis=0)
    return baseline+shift[len(GRID)//2], (curves+shift)@posterior, posterior


def gaussian_fit(curves,y,pair,prior,cov,noise):
    """Conditional mixture over clock with a correlated additive discrepancy."""
    a=list(pair)
    gram=cov[np.ix_(a,a)]+noise**2*np.eye(len(a))
    err=y[a,None]-curves[a]
    coeff=np.linalg.solve(gram,err)
    weights=np.log(prior)-.5*np.sum(err*coeff,axis=0)
    p=np.exp(weights-logsumexp(weights))
    fit=(curves + cov[:,a]@coeff)@p
    return fit,p


def prior_strength_covariance(curves,prior,cov):
    mean=curves@prior
    centered=curves-mean[:,None]
    return (centered*prior)@centered.T+cov


def covariance_design(curves,prior,cov,pairs,noise):
    full=prior_strength_covariance(curves,prior,cov)
    score=[]
    for a,b in pairs:
        xy=full[:,[a,b]]
        gram=full[np.ix_([a,b],[a,b])]+noise**2*np.eye(2)
        score.append(np.sum(xy.T*np.linalg.solve(gram,xy.T))/len(curves))
    return np.array(score)


def evaluate_source(cases,protocol,prior,noise,store_shift,discrepancy=20.):
    src=cases[0]["source"]
    T,t,y,storage=np.array([[float(r[k]) for r in cases] for k in (
        "final_temperature_c","final_time_h","ys_mpa","room_temperature_storage_h")])
    storage+=store_shift
    curves=response(T,t,storage)
    middle=len(GRID)//2
    slope=(curves[:,middle+1]-curves[:,middle-1])/(GRID[middle+1]-GRID[middle-1])
    possible=list(combinations(range(len(t)),2))
    info=expected_shape_information(curves,possible,noise,prior)
    pairs=np.array(possible)
    local=np.abs(slope[pairs[:,1]]-slope[pairs[:,0]])
    nominal=np.abs(curves[pairs[:,1],middle]-curves[pairs[:,0],middle])
    spacing=np.abs(np.log(t[pairs[:,1]])-np.log(t[pairs[:,0]]))
    distance=((T[:,None]-T)/20.)**2+((np.log(t[:,None])-np.log(t))/1.)**2
    cov=50.**2+discrepancy**2*np.exp(-.5*distance)
    robust=covariance_design(curves,prior,cov,possible,noise)
    partitions=[np.array([i]) for i in range(len(y))] if protocol=="condition" else [
        np.flatnonzero(T==temp) for temp in np.unique(T)
    ]
    rows,chosen=[],[]
    for tests in partitions:
        mask=~np.isin(pairs,tests).any(axis=1)
        candidates=np.flatnonzero(mask)
        if not len(candidates):
            continue
        comparison=[
            ("Predictive variance", [candidates[np.argmax(robust[mask])]]),
            ("Expected shape information", [candidates[np.argmax(info[mask])]]),
            ("Local D-optimal", [candidates[np.argmax(local[mask])]]),
            ("Nominal strength span", [candidates[np.argmax(nominal[mask])]]),
            ("Log-time span", [candidates[np.argmax(spacing[mask])]]),
            ("All eligible pairs", candidates),
        ]
        baseline=curves[:,middle]
        for method,pair_indices in comparison:
            for pair_idx in pair_indices:
                pair=possible[pair_idx]
                a,b=pair
                offset, shifted, post=calibrate(curves,y,pair,prior,noise)
                if method=="All eligible pairs":
                    gp=np.full_like(offset,np.nan)
                    hybrid=gp
                else:
                    gp,_=gaussian_fit(curves[:,middle:middle+1],y,pair,np.ones(1),cov,noise)
                    hybrid,_=gaussian_fit(curves,y,pair,prior,cov,noise)
                mean_clock=np.dot(GRID,post)
                expected_noise=np.sqrt(np.dot((GRID-mean_clock)**2,post))
                for test in tests:
                    rows.append(dict(source=src,kind=cases[test]["kind"],protocol=protocol,
                        strategy=method,test_id=cases[test]["condition_id"],temperature=T[test],
                        time_h=t[test],obs_mpa=y[test],nominal_mpa=baseline[test],
                        one_mpa=baseline[test]+y[a if abs(slope[a])<abs(slope[b]) else b]-baseline[a if abs(slope[a])<abs(slope[b]) else b],
                        offset_mpa=offset[test],clock_mpa=shifted[test],gp_mpa=gp[test],hybrid_mpa=hybrid[test],
                        first=cases[a]["condition_id"],second=cases[b]["condition_id"],
                        slope_span=local[pair_idx],expected_information=info[pair_idx],clock=np.exp(mean_clock),
                        clock_log_sd=expected_noise))
                if method!="All eligible pairs":
                    chosen.append(dict(source=src,protocol=protocol,partition=cases[tests[0]]["condition_id"] if protocol=="condition" else T[tests[0]],
                        strategy=method,first=cases[a]["condition_id"],second=cases[b]["condition_id"],
                        first_slope=slope[a],second_slope=slope[b],first_y=y[a],second_y=y[b]))
    return rows,chosen


def summarize(rows):
    table=[]
    for proto in sorted({r["protocol"] for r in rows}):
        select=[r for r in rows if r["protocol"]==proto]
        sources=sorted({r["source"] for r in select})
        subsets=[(s,[r for r in select if r["source"]==s]) for s in sources]
        subsets.append(("Primary pooled",[r for r in select if r["kind"]=="Tensile marker"]))
        for source,subset in subsets:
            for method in sorted({r["strategy"] for r in subset}):
                use=[r for r in subset if r["strategy"]==method]
                models=("nominal_mpa","one_mpa","offset_mpa","clock_mpa","gp_mpa","hybrid_mpa")
                for col in models[:4] if method=="All eligible pairs" else models:
                    per_test={}
                    for r in use:
                        error=r[col]-r["obs_mpa"]
                        score=(abs(error),error**2,error, int((r[col]>=300)==(r["obs_mpa"]>=300)))
                        per_test.setdefault(r["test_id"],[]).append(score)
                    points=np.array([np.mean(values,axis=0) for values in per_test.values()])
                    table.append(dict(protocol=proto,source=source,strategy=method,model=col,n=len(points),
                        mae=points[:,0].mean(),rmse=np.sqrt(points[:,1].mean()),bias=points[:,2].mean(),threshold_agreement=points[:,3].mean()))
    return table


def main():
    RESULTS.mkdir(exist_ok=True)
    cases=load()
    groups=[[r for r in cases if r["source"]==s] for s in sorted({r["source"] for r in cases})]
    rows, chosen, sensitivity=[],[],[]
    for g in groups:
        for proto in ("condition","temperature"):
            predictions,selections=evaluate_source(g,proto,make_prior(BAND),NOISE,0.)
            rows.extend(predictions)
            chosen.extend(selections)
    for noise,scale,discrepancy in ((4.,BAND,20.),(16.,BAND,20.),(8.,np.log(1.5),20.),
                                    (8.,np.log(3),20.),(8.,BAND,0.),(8.,BAND,40.)):
        scenario=[]
        for g in groups:
            val,_=evaluate_source(g,"condition",make_prior(scale),noise,0.,discrepancy)
            scenario.extend(val)
        sensitivity.extend({"noise_mpa":noise,"prior_log_width":scale,"discrepancy_sd":discrepancy,**m} for m in summarize(scenario))
    for delay in (4.,24.):
        g=next(g for g in groups if g[0]["kind"]=="Representative curve node")
        val,_=evaluate_source(g,"temperature",make_prior(BAND),NOISE,delay)
        sensitivity.extend({"noise_mpa":NOISE,"prior_log_width":BAND,"discrepancy_sd":20.,**m,"storage_h":delay} for m in summarize(val))
    for item in sensitivity:
        item.setdefault("storage_h",0.)
    save("predictions",rows)
    save("selected_pairs",chosen)
    save("metrics",summarize(rows))
    save("sensitivity",sensitivity)


if __name__=="__main__":
    main()
