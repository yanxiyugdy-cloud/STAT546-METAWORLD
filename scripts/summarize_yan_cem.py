"""Build the per-checkpoint CEM table, matched contrasts, and presentation figures."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_yan_cem import REPORT, RUNS, VARIANTS, SEEDS, LETTERS, hashes_before_evaluation

NAMES = {"A":"Original", "B":"Validation selection", "C":"Three restarts"}
COLORS = {5461:"#12628b",5462:"#b34d14",5463:"#277760"}
MARKERS = {5461:"o",5462:"s",5463:"^"}

def tables(splits):
    summaries, contrasts = [], []
    for split in splits:
        folder = REPORT / split
        meta = json.loads((folder/"summary.json").read_text())
        episodes = pd.read_csv(folder/"episodes.csv")
        assert episodes.groupby(["policy", "task_id"]).size().eq(1).all()
        for label, val in meta["policies"].items():
            variant, seed = ("HW3", None) if label == "HW3" else label.split("-")
            row = dict(split=split, policy=label, variant=variant, seed=seed,
                       tasks=val["episodes"], mean_return=val["mean_return"],
                       episode_sd=val["episode_sd"], successes=val["successes"],
                       success_rate=val["success_rate"], by_150=val["success_by_150"],
                       median_step_success_only=val["median_first_success_conditional_on_success"])
            if seed is not None:
                name = next(v for v in VARIANTS if LETTERS[v]==variant)
                info = json.loads((RUNS/f"{name}_{seed}"/"summary.json").read_text())
                row.update(selected_round=info["selected"]["global_iteration"],
                           candidate_steps=info["budget"]["candidate_steps"],
                           monitoring_steps=info["budget"]["monitoring_steps"],
                           run_wall_minutes=info["elapsed_seconds"]/60)
            summaries.append(row)
        pivot = episodes.pivot(index="task_id",columns="policy",values="return_sum")
        fast = episodes.assign(fast=episodes.first_success.le(150)).pivot(index="task_id",columns="policy",values="fast")
        success = episodes.pivot(index="task_id",columns="policy",values="success_any")
        assert not pivot.isna().any().any()
        for s in SEEDS:
            for control, variant in (("A","B"),("B","C"),("A","C")):
                left,right = f"{control}-{s}",f"{variant}-{s}"
                delta = pivot[right]-pivot[left]
                contrasts.append(dict(split=split,seed=s,contrast=f"{variant}-{control}",tasks=len(delta),
                                      paired_return_gain=delta.mean(),episode_paired_se=delta.sem(),
                                      success_gain_pp=100*(success[right].mean()-success[left].mean()),
                                      by_150_gain_pp=100*(fast[right].mean()-fast[left].mean())))
    frame = pd.DataFrame(summaries)
    frame.to_csv(REPORT/"main_results.csv",index=False,float_format="%.9g")
    trained = frame[frame.variant.isin(["A", "B", "C"])]
    seed_summary = trained.groupby(["split","variant"], sort=False).agg(
        seeds=("seed","count"), avg_return=("mean_return","mean"),
        sd_return_between_seeds=("mean_return","std"), avg_success=("success_rate","mean"),
        avg_success_by_150=("by_150","mean"), sd_by_150_between_seeds=("by_150","std"),
        min_run_wall_minutes=("run_wall_minutes","min"), max_run_wall_minutes=("run_wall_minutes","max"))
    seed_summary.to_csv(REPORT/"across_training_seeds.csv",float_format="%.9g")
    comparisons = pd.DataFrame(contrasts)
    comparisons.to_csv(REPORT/"paired_contrasts.csv",index=False,float_format="%.9g")
    return frame, comparisons

def style(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",color="#d7dfe2",lw=.65)
    ax.set_axisbelow(True)

def training_plot():
    fig,axes = plt.subplots(2,3,figsize=(10.8,6.0),sharex=True,sharey="row")
    for c,variant in enumerate(VARIANTS):
        letter=LETTERS[variant]
        axes[0,c].set_title(f"{letter}   {NAMES[letter]}",loc="left",fontsize=12,weight="bold")
        for s in SEEDS:
            df=pd.read_csv(RUNS/f"{variant}_{s}"/"history.csv")
            cost=(df.candidate_steps+df.training_monitor_steps+df.validation_steps)/1e6
            for r,field in enumerate(["pop_mean","monitor_return"]):
                ax=axes[r,c]
                ax.plot(cost,df[field],lw=1.45,color=COLORS[s],label=str(s))
                if r==1:
                    chosen=json.loads((RUNS/f"{variant}_{s}"/"summary.json").read_text())["selected"]["global_iteration"]-1
                    ax.scatter(cost.iloc[chosen],df[field].iloc[chosen],s=35,color=COLORS[s],edgecolor="white",linewidth=.6,zorder=4)
        for ax in axes[:,c]:
            style(ax);ax.set_xlim(0,1.235);ax.set_xticks([0,.4,.8,1.2])
            if c==2:
                for boundary in [.404,.808]: ax.axvline(boundary,color="#777777",lw=.9,linestyle=":")
    axes[0,0].set_ylabel("Candidate mean return");axes[1,0].set_ylabel("Monitored mean return")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,title="Training seed",loc="upper right",bbox_to_anchor=(.99,.995),ncol=3,frameon=False,fontsize=9)
    fig.text(.075,.972,"CEM under a matched interaction budget",fontsize=16,weight="bold",va="top")
    fig.supxlabel("Training and monitoring steps (millions)",y=.091,fontsize=11)
    fig.text(.075,.020,"Dots mark the selected checkpoint. A monitors training tasks; B and C monitor validation tasks. Dotted lines mark C restarts.",fontsize=9)
    fig.subplots_adjust(left=.080,right=.979,top=.805,bottom=.19,hspace=.21,wspace=.16)
    fig.savefig(REPORT/"01_training_progress.png",dpi=200)
    plt.close(fig)

def outcomes_plot(frame,splits):
    fig,axes=plt.subplots(2,len(splits),figsize=(9.4 if len(splits)==2 else 7.7,6.5),sharex=True,sharey="row",squeeze=False)
    fig.text(.09,.966,"Every training seed on the same evaluation tasks",fontsize=15,weight="bold",va="top")
    for c,split in enumerate(splits):
        sub=frame[frame.split==split]
        base=sub[sub.policy=="HW3"].iloc[0]
        axes[0,c].set_title(f"{split.capitalize()}   /   {int(base.tasks)} tasks",fontsize=12,loc="left",weight="bold")
        for rr,field in enumerate(["mean_return","by_150"]):
            ax=axes[rr,c];style(ax)
            mult=100 if rr else 1
            ax.axhline(base[field]*mult,ls="--",lw=1.1,color="#424242",label="Frozen HW3")
            for j,s in enumerate(SEEDS):
                ordered=sub[sub.seed==str(s)].set_index("variant").loc[["A","B","C"]]
                x=np.arange(3)+(j-1)*.035
                ax.plot(x,ordered[field]*mult,marker=MARKERS[s],color=COLORS[s],ms=6,lw=1.3,label=str(s))
            ax.set_xlim(-.17,2.17);ax.set_xticks([0,1,2],["A · Original","B · Selection","C · Restarts"])
            if rr:ax.set_ylim(-4,105)
    axes[0,0].set_ylabel("Mean cumulative return");axes[1,0].set_ylabel("Success by step 150 (%)")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.52,.045))
    fig.text(.10,.015,"Lines connect the same training seed. Step-150 rates include failures in the denominator.",fontsize=9)
    fig.subplots_adjust(left=.105,right=.976,top=.845,bottom=.175,hspace=.13,wspace=.11)
    fig.savefig(REPORT/"02_paired_outcomes.png",dpi=200)
    plt.close(fig)

if __name__=="__main__":
    freeze=json.loads((REPORT/"cem_freeze.json").read_text())
    assert freeze["inputs"]==hashes_before_evaluation()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-only", action="store_true")
    args=parser.parse_args()
    splits=["validation"] if args.validation_only else ["validation","test"]
    frame,comparisons=tables(splits)
    training_plot()
    outcomes_plot(frame,splits)
