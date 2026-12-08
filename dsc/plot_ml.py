"""Publication-size plots for the DSC and process-only AA6082 benchmarks."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from train_dsc import CLASSIC, NEURAL, WINDOWS, csv_rows


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "aa6082_study" / "machine_learning" / "figures"
PROJECT = HERE
DATA = HERE / "data"
TEAL, BLUE, RED, GRAY, GOLD = "#007C79", "#365F92", "#A84E39", "#66707C", "#906617"
MODELS = CLASSIC + NEURAL
SHORT = ("Mean", "Ridge", "LASSO", "PLS", "RBF-SVR", "Random forest", "Residual MLP", "CNN mean", "CNN attention", "CNN phase attention")


def load(folder, name):
    base = DATA if folder == "data" else PROJECT / folder
    return csv_rows(base / (name + ".csv"))


def title(ax, letter, name):
    ax.set_title(f"({letter}) {name}",loc="left",fontweight="bold")


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=320, facecolor="white")
    plt.close(fig)


def data_and_representation():
    metadata=load("data","dsc_conditions")
    with np.load(DATA / "dsc_curves.npz") as shared:
        t, x = shared["temperature"], shared["corrected"]
    sample = ("6016_W","6061_NA_22d","6063_DAA_6h@200°C","6082_DAA_6h@190°C")
    fig,(a,b)=plt.subplots(1,2,figsize=(7.65,3.05),layout="constrained",width_ratios=(1,1.6))
    alloys = ("AA6016","AA6061","AA6063","AA6082")
    n = [sum(r["alloy"]==k for r in metadata) for k in alloys]
    scans = [sum(int(r["n_scans"]) for r in metadata if r["alloy"]==k) for k in alloys]
    pos=np.arange(4)
    a.barh(pos,scans,color="#D5DEE5",label="Labeled scans")
    a.barh(pos,n,color=BLUE,label="Unique conditions")
    for index,count in enumerate(n):
        a.text(count+.7,index,str(count),va="center",fontsize=8)
    a.set(yticks=pos,yticklabels=alloys,xlabel="Number of records",xlim=(0,52)); a.invert_yaxis()
    a.legend(loc="lower right",frameon=False,fontsize=8)
    title(a,"a","DSCorr coverage")
    b.axvspan(230,270,color=TEAL,alpha=.12,label="230–270 °C prior")
    for key,color in zip(sample,(BLUE,RED,GOLD,TEAL),strict=True):
        i=next(j for j,r in enumerate(metadata) if r["condition_id"]==key)
        label=f"{metadata[i]['alloy']}, {float(metadata[i]['ys_mpa']):.0f} MPa"
        b.plot(t,x[i],color=color,label=label)
    b.axhline(0,color="#999999",lw=.65)
    b.set(xlabel="DSC temperature (°C)",ylabel="Corrected DSC signal (source units)",xlim=(50,580))
    b.legend(loc="best",fontsize=7.4,frameon=False)
    title(b,"b","Representative thermograms")
    save(fig,"ML1_DSC_data_coverage")


def benchmark(exporter=save):
    corrected=load("results_dsc","dsc_metrics")
    raw=load("results_raw","dsc_metrics")
    fig,axs=plt.subplots(1,2,figsize=(8,4.3),sharey=True,layout="constrained")
    y=np.arange(len(MODELS))
    for i,(ax,protocol,heading) in enumerate(zip(axs,("condition_holdout","alloy_holdout"),
                                             ("Withheld treatment conditions","Entire alloy withheld"),strict=True)):
        def get(data,model):
            return float(next(r["mae_mpa"] for r in data if r["alloy"]=="all" and r["protocol"]==protocol and r["model"]==model))
        values=[get(corrected,k) for k in MODELS]
        colors=[GRAY if k=="Mean" else BLUE if k in CLASSIC else TEAL if k==NEURAL[3] else "#63958E" for k in MODELS]
        ax.barh(y,values,color=colors,height=.50)
        ax.scatter([get(raw,k) for k in MODELS],y-.17,s=18,marker="D",edgecolors=RED,facecolors="white",linewidths=.9,zorder=3)
        for j,v in enumerate(values):
            ax.text(v+2.0,j+.24,f"{v:.1f}",fontsize=7.5,va="center")
        ax.set(xlabel="Out-of-fold MAE (MPa)",xlim=(0,92))
        title(ax,chr(97+i),heading)
    axs[0].set(yticks=y,yticklabels=SHORT); axs[0].invert_yaxis()
    fig.legend(handles=(Line2D([],[],lw=5,color=BLUE,label="Corrected DSC (bars)"),
                        Line2D([],[],ls="",marker="D",markerfacecolor="white",markeredgecolor=RED,label="Raw DSC (diamonds)")),
               loc="outside lower center",ncols=2,frameon=False)
    exporter(fig,"ML2_model_benchmarks")


def attention(exporter=save):
    weights=load("results_dsc","dsc_attention")
    masks=load("results_dsc","dsc_window_occlusion")
    comp=load("results_dsc","dsc_attention_bootstrap")
    fig,(a,b,c)=plt.subplots(1,3,figsize=(8.85,3.38),layout="constrained",width_ratios=(1,1.1,1.25))
    xs=np.arange(len(WINDOWS))
    for idx,(key, color,label) in enumerate(((NEURAL[2],BLUE,"Learned attention"),(NEURAL[3],TEAL,"Phase attention"))):
        means=[]
        for window in WINDOWS:
            means.append(np.mean([float(r["weight"]) for r in weights if r["protocol"]=="condition_holdout" and r["model"]==key and r["window_c"]==window]))
        a.bar(xs+(idx-.5)*.34,100*np.array(means),.34,color=color,label=label)
    a.axhline(100/7,color=GRAY,lw=.8,ls=":")
    a.set(ylabel="Mean pooling weight (%)",xticks=xs,xticklabels=WINDOWS); a.tick_params(axis="x",rotation=78)
    a.legend(frameon=False,fontsize=7)
    title(a,"a","Pooling by temperature")
    for idx,(key,color,label) in enumerate(((NEURAL[1],GRAY,"Equal pooling"),(NEURAL[3],TEAL,"Phase attention"))):
        effect=[np.mean([float(row["abs_error_change_mpa"]) for row in masks if row["protocol"]=="condition_holdout" and row["model"]==key and row["window_c"]==window]) for window in WINDOWS]
        b.bar(xs+(idx-.5)*.34,effect,.33,color=color,label=label)
    b.set(ylabel="MAE increase on masking (MPa)",xticks=xs,xticklabels=WINDOWS); b.tick_params(axis="x",rotation=78)
    b.legend(frameon=False,fontsize=7)
    title(b,"b","Mask each full-model window")
    filters=[r for r in comp if r["comparator"] in (NEURAL[2],NEURAL[3])]
    for i, p in enumerate(filters):
        middle, lo, hi = (float(p[k]) for k in ("delta_mae_mpa","conditional_bootstrap_p025","conditional_bootstrap_p975"))
        c.errorbar(middle,i,xerr=[[middle-lo],[hi-middle]],fmt="o",capsize=3,color=TEAL if p["comparator"]==NEURAL[3] else BLUE)
    c.axvline(0,color=GRAY,ls=":",lw=.8)
    c.set(yticks=np.arange(4),yticklabels=("Condition / learned","Condition / phase","Alloy / learned","Alloy / phase"),xlabel="MAE difference vs equal pooling (MPa)",xlim=(-3.8,11.2))
    c.invert_yaxis()
    title(c,"c","Paired performance difference")
    exporter(fig,"ML3_attention_ablation")


def transfer():
    data=load("results_transfer","matched_transfer_metrics")
    labels=("LASSO",NEURAL[0],NEURAL[1],NEURAL[3])
    levels=("No anchor","One anchor, offset","One anchor, DSC difference")
    fig,axs=plt.subplots(1,2,figsize=(8,3.25),sharey=True,layout="constrained")
    for i,(axis,alloy,name) in enumerate(zip(axs,("all","AA6082"),("All alloys (46 conditions)","AA6082 only (12 conditions)"),strict=True)):
        for j,(key,color) in enumerate(zip(levels,(BLUE,TEAL,GOLD),strict=True)):
            vals=[float(next(row["mae_mpa"] for row in data if row["model"]==method and row["design"]==key and row["alloy"]==alloy)) for method in labels]
            axis.bar(np.arange(4)+(j-1)*.22,vals,.21,label=key,color=color)
        axis.set(xticks=range(4),xticklabels=("LASSO","Residual MLP","CNN mean","Phase attn"),ylim=(0,110))
        title(axis,chr(97+i),name)
    axs[0].set_ylabel("Matched-condition MAE (MPa)")
    handles,descriptions=axs[0].get_legend_handles_labels()
    fig.legend(handles,descriptions,loc="outside lower center",ncols=3,frameon=False,fontsize=8)
    save(fig,"ML4_one_anchor_transfer")


def process():
    src=load("results_process","aa6082_process_metrics")
    pred=load("results_process","aa6082_process_predictions")
    fig,(a,b)=plt.subplots(1,2,figsize=(8.0,3.48),layout="constrained",width_ratios=(1,1.15))
    models=("Published kinetics","Ridge","RBF-SVR","Random forest","Physics + Ridge residual")
    rownames=("Kinetics","Ridge","RBF-SVR","Random forest","Kinetics + Ridge")
    groups=("Hydro extrusion","DSCorr sheet","Li sheet","Kuczek sheet","Xia sheet")
    for j, (test,color,label) in enumerate((("all",BLUE,"Condition-weighted"),("source-macro",TEAL,"Source-weighted"))):
        a.barh(np.arange(5)+(j-.5)*.29,[float(next(r["mae_mpa"] for r in src if r["model"]==k and r["held_out_source"]==test)) for k in models],
               .28,label=label,color=color)
    a.set(yticks=range(5),yticklabels=rownames,xlabel="MAE (MPa)",xlim=(0,42)); a.invert_yaxis()
    a.legend(frameon=False,fontsize=7,loc="lower right")
    title(a,"a","Five source holdouts")
    b.plot([150,365],[150,365],ls=":",color=GRAY,lw=.8)
    for idx,(group,color,marker) in enumerate(zip(groups,(BLUE,TEAL,RED,GOLD,GRAY),("o","s","^","D","X"),strict=True)):
        chosen=[r for r in pred if r["held_out_source"]==group and r["model"]==models[-1]]
        y=[float(r["observed_ys_mpa"]) for r in chosen]; yh=[float(r["predicted_ys_mpa"]) for r in chosen]
        b.scatter(y,yh,s=25,color=color,marker=marker,label=f"{group} ({len(chosen)})",alpha=.83)
    b.set(xlabel="Measured yield strength (MPa)",ylabel="Predicted yield strength (MPa)",xlim=(150,365),ylim=(150,365))
    b.legend(frameon=False,fontsize=7,loc="lower right")
    title(b,"b","Physics-residual predictions")
    save(fig,"ML5_process_only_validation")


def draw(project=HERE,data=HERE/"data",out=OUT):
    global PROJECT,DATA,OUT
    PROJECT,DATA,OUT=project,data,out
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"axes.labelsize":9,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.75,
                         "xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,"lines.linewidth":1.35})
    for plot in (data_and_representation,benchmark,attention,transfer,process):
        plot()


if __name__ == "__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--project",type=Path,default=HERE)
    args.add_argument("--data",type=Path,default=DATA)
    args.add_argument("--out",type=Path,default=OUT)
    parsed=args.parse_args()
    draw(parsed.project,parsed.data,parsed.out)
