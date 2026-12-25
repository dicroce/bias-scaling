"""Generate manuscript figures from archived data and development renders."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
TEAL,INK,RUST = "#00766f","#19364a","#b85031"
plt.rcParams.update({"font.size":10,"text.color":INK,"axes.labelcolor":INK,
    "xtick.color":INK,"ytick.color":INK,"axes.spines.top":False,
    "axes.spines.right":False,"axes.edgecolor":"#a9babb"})


def read(name):
    with (ROOT/"evidence"/name).open() as f:
        return list(csv.DictReader(f))


def finish(fig,name):
    fig.savefig(ROOT/"manuscript"/(name+".png"),dpi=240,facecolor="white")
    plt.close(fig)


def plots():
    from teach.render import _draw
    from teach.manifest import C,NAMES
    assert C["version"]==20
    fig,axs = plt.subplots(3,8,figsize=(7.3,2.35))
    fig.subplots_adjust(left=.10,right=.99,bottom=.02,top=.85,wspace=.02,hspace=.04)
    for row,ev in enumerate([0,-3,-6]):
        batches = [_draw("dev",C["panel"],i,dev_stops=ev) for i in range(2)]
        x = np.concatenate([b["random"] for b in batches])[::8]
        for col,ax in enumerate(axs[row]):
            ax.imshow(x[col],interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row==0:
                ax.set_title(NAMES[col].title(),fontsize=9)
            if col==0:
                ax.set_ylabel(["Day","1/8","1/64"][row],rotation=0,labelpad=20,va="center",fontsize=9)
    finish(fig,"scenes")
    held = json.loads((ROOT/"evidence/validation/results.json").read_text())["synthetic"]
    keys = ("single", "triple", "channel")
    fig,ax = plt.subplots(figsize=(7.3,2.55))
    fig.subplots_adjust(left=.22,right=.93,top=.80,bottom=.22)
    for i,key in enumerate(keys):
        a,b = held["methods"][key]["overall"], held["transfers"][key]["overall"]
        ax.plot([a,b],[2-i]*2,color="#99b3b4",lw=2)
        for v,c,dx,ha,label in [(a,TEAL,1,"left","Own classifier"),(b,RUST,-1,"right","Other classifiers")]:
            ax.scatter(v,2-i,color=c,s=52,label=label if i==0 else None,zorder=3)
            ax.text(v+dx,2-i,f"{v:.1f}",ha=ha,va="center",fontsize=9)
    ax.set(yticks=[2,1,0],yticklabels=["First layer","Each layer","Each channel"],
           xlim=(59,101),ylim=(-.5,2.5),xlabel="Mean accuracy across three exposures (%)")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,fontsize=9)
    ax.grid(axis="x",alpha=.18)
    finish(fig,"transfer")
    fig,axes = plt.subplots(1,3,sharey=True,figsize=(7.3,2.8))
    fig.subplots_adjust(left=.105,right=.985,bottom=.14,top=.85,wspace=.12)
    for ax,key,title in zip(axes,keys,["First-layer scalar","Per layer","Per channel"],strict=True):
        own = np.mean(held["methods"][key]["per_seed"],axis=1)
        other = np.mean(held["transfers"][key]["recipients"],axis=1)
        ax.plot([0,1],np.stack((own,other)),color="#89a6ac",lw=1.1,alpha=.8)
        for x,vals,color in [(0,own,TEAL),(1,other,RUST)]:
            ax.scatter(np.full(len(vals),x),vals,color=color,s=20,alpha=.85,zorder=3)
        ax.set(xlim=(-.25,1.25),ylim=(48,101),xticks=[0,1],xticklabels=["Own","Transfer"])
        ax.set_title(title,weight="bold",fontsize=10)
        ax.grid(axis="y",alpha=.2)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Mean accuracy (%)",fontsize=9)
    finish(fig,"recipients")
    rows = read("8B/summary.csv")
    fig,ax = plt.subplots(figsize=(7.3,3.15))
    fig.subplots_adjust(left=.11,right=.97,bottom=.2,top=.84)
    for ev,c,l,marker in [(0,INK,"Daylight","o"),(-3,TEAL,"1/8 light","s"),(-6,RUST,"1/64 light","^")]:
        data = sorted((float(r["scale"])*100,float(r["mean"])) for r in rows
                      if int(r["ev"])==ev and r["condition"]=="clean")
        ax.plot(*zip(*data),label=l,color=c,marker=marker,lw=1.9,ms=5)
    ax.set(xlabel="First-layer bias retained (%)",ylabel="Accuracy (%)",ylim=(0,104),
           xticks=[0,12.5,25,50,75,100],xticklabels=["0","12.5","25","50","75","100"])
    ax.axhline(12.5,ls=":",color=INK,lw=1)
    ax.grid(axis="y",alpha=.2)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=3,frameon=False)
    finish(fig,"sweep")
    fig,axs = plt.subplots(1,2,figsize=(7.3,3.45))
    fig.subplots_adjust(left=.09,right=.98,top=.82,bottom=.19,wspace=.22)
    pairs = read("8H/pairs.csv")
    for ax,k,title in zip(axs,["single","channel"],["First-layer scalar","112 channel multipliers"]):
        data = np.full((5,5),np.nan)
        for r in pairs:
            if r["condition"]=="dark" and r["method"]==k:
                data[int(r["target"])-7001,int(r["source"])-7001]=float(r["accuracy"])
        assert np.isfinite(data).all()
        ax.imshow(data,vmin=12.5,vmax=100,cmap=LinearSegmentedColormap.from_list("bias",["#f6f4ed","#00635f"]))
        ax.set(xticks=range(5),yticks=range(5),xticklabels=range(1,6),yticklabels=range(1,6),xlabel="Controller donor")
        ax.set_title(title,weight="bold",fontsize=10)
        for (i,j),v in np.ndenumerate(data):
            ax.text(j,i,f"{v:.1f}",ha="center",va="center",fontsize=9,color="white" if v>64 else INK)
            if i==j:
                ax.add_patch(Rectangle((j-.47,i-.47),.94,.94,fill=False,ec="#e4ac5e",lw=1.6))
    axs[0].set_ylabel("Receiving classifier")
    finish(fig,"swaps")


if __name__=="__main__":
    plots()
