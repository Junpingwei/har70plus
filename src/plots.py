import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from data import activities


models = ["LR","DT","RF","MLP"]
titles = ["Logistic regression","Decision tree","Random forest","MLP"]
colors = ["#1d426b","#a04b15","#148576","#8452ae"]
marks = ["o","s","^","D"]
ink = "#18314c"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#cad3dd","text.color":ink,
                     "axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
                     "xtick.major.size":0,"ytick.major.size":0,"pdf.fonttype":42})


def finish(fig,folder,name,caption):
    fig.text(.035,.028,caption,fontsize=9,color="#435d71")
    for ext in ["png","pdf"]:
        fig.savefig(folder/(name+"."+ext),dpi=200,facecolor="white")
    plt.close(fig)


def new_plot(title,subtitle,height=5):
    fig,ax = plt.subplots(figsize=(10,height))
    fig.subplots_adjust(left=.095,bottom=.21,top=.73,right=.975)
    fig.text(.035,.925,title,size=16,weight="bold")
    fig.text(.035,.861,subtitle,size=10)
    ax.set_axisbelow(True)
    return fig,ax


def legend(ax):
    ax.legend(loc="lower left",bbox_to_anchor=(-.015,1),ncol=4,frameon=False,
              handletextpad=.25,columnspacing=1.8)


def participants(path,folder):
    p = pd.read_csv(path/"participants.csv")
    p = p[p.sensor=="both"].pivot(index="subject",columns="model",values="error")
    fig,ax = new_plot("Error for each held-out participant",
                      "Both sensors   /   Each point uses one person's out-of-fold windows.")
    x = np.arange(len(p))
    ax.grid(axis="y",color="#e1e7ed")
    for i in range(1,6):
        ax.axvline(3*i-.5,color="#ccd6df",lw=.7,ls="--")
    for k,m in enumerate(models):
        ax.scatter(x+(k-1.5)*.145,p[m],s=31,c=colors[k],marker=marks[k],label=titles[k])
    ax.set_xticks(x,p.index,fontsize=9)
    ax.set_xlim(-.55,len(x)-.45)
    ax.set_ylim(-.009,p.max().max()*1.1)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set(xlabel="Participant ID",ylabel="Window error rate")
    legend(ax)
    finish(fig,folder,"participants","Dashed lines separate outer folds. Individual observations show the spread behind the mean.")


def sensors_plot(path,folder):
    df = pd.read_csv(path/"summary.csv")
    df = df[df.metric=="error"]
    fig,ax = new_plot("Error by sensor placement",
                     "Each participant has equal weight. All configurations use the same windows and folds.")
    ax.grid(axis="y",color="#e1e7ed")
    x = np.arange(3)
    for i,m in enumerate(models):
        g = df[df.model==m].set_index("sensor").loc[["back","thigh","both"]]
        limit = [g.estimate-g.lo,g.hi-g.estimate]
        ax.errorbar(x+(i-1.5)*.145,g.estimate,yerr=limit,fmt=marks[i],color=colors[i],
                    capsize=4,markersize=6,lw=1.7,label=titles[i])
    ax.set_xticks(x,["Back only","Thigh only","Back + thigh"])
    ax.set_xlim(-.5,2.5)
    ax.set_ylim(0,df.hi.max()*1.12)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_ylabel("Mean error rate")
    legend(ax)
    finish(fig,folder,"sensors","Bars show 95% bootstrap intervals across 18 participants. Paired differences are in sensor_pairs.csv.")


def by_class(path,folder):
    p = pd.read_csv(path/"activities.csv")
    p = p[p.sensor=="both"]
    fig,ax = new_plot("Which activities are hardest to recognize?",
                      "Both sensors   /   Each activity averages only over participants with observed windows.",6.5)
    fig.subplots_adjust(left=.23,bottom=.14,top=.76,right=.96)
    y = np.arange(len(activities))
    ax.grid(axis="x",color="#e1e7ed")
    labels = []
    for i,m in enumerate(models):
        g = p[p.model==m].set_index("activity").loc[activities]
        ax.errorbar(g.mean_error,y+(i-1.5)*.195,xerr=[g.mean_error-g.lo,g.hi-g.mean_error],
                    fmt=marks[i],ms=5,color=colors[i],lw=1.5,capsize=2.6,label=titles[i])
        if i==0:
            labels = [f"{a}   ({r.people}, {r.windows:,})" for a,r in g.iterrows()]
    ax.set_yticks(y,labels,fontsize=9)
    ax.set_ylim(len(y)-.46,-.54)
    ax.set_xlim(-.02,1.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_xlabel("Mean class error (1 − recall)")
    legend(ax)
    finish(fig,folder,"class_errors","Parentheses give participants and windows. Bars show 95% participant bootstrap intervals.")


def matrix_plot(path,folder):
    df = pd.read_csv(path/"confusion.csv")
    fig,axes = plt.subplots(2,2,figsize=(10,9))
    fig.subplots_adjust(left=.111,right=.985,top=.852,bottom=.135,wspace=.29,hspace=.52)
    fig.text(.035,.945,"Where the models make mistakes",size=16,weight="bold")
    fig.text(.035,.909,"Both sensors   /   Rows show true activities. Columns show predictions. Each row sums to 100% before rounding.",size=10)
    cmap = LinearSegmentedColormap.from_list("rates",["#f0f5fa","#9bcac9","#287e85","#123651"])
    for i,m in enumerate(models):
        ax = axes.flat[i]
        g = df[(df.sensor=="both")&(df.model==m)]
        arr = g.fraction.values.reshape(7,7)
        ax.imshow(arr,aspect="auto",vmin=0,vmax=1,cmap=cmap)
        ax.set_title(titles[i],loc="left",color=ink,fontweight="bold",fontsize=11,pad=8)
        ax.set_xticks(range(7),activities,rotation=32,ha="right",fontsize=8.3)
        ax.set_yticks(range(7),activities,fontsize=8.3)
        ax.spines[["bottom","left"]].set_visible(False)
        for (a,b),v in np.ndenumerate(arr):
            t = "0" if v==0 else ("<0.1" if v<.001 else f"{100*v:.1f}")
            ax.text(b,a,t,ha="center",va="center",fontsize=8.2,
                    color="white" if v>.59 else ink,weight="bold" if a==b else "normal")
    finish(fig,folder,"confusion","Pooled over held-out windows. Cell counts and participant bootstrap intervals are in confusion.csv.")


def paired_plot(path,folder):
    df = pd.read_csv(path/"vs_lr.csv")
    g = df[(df.sensor=="both")&(df.metric=="error")].set_index("model")
    fig,ax = new_plot("Error reduction relative to logistic regression",
                      "Both sensors   /   Positive values favor the alternative model. Negative values favor logistic regression.",4.3)
    fig.subplots_adjust(left=.18,right=.705,bottom=.26,top=.72)
    ax.axvline(0,color=ink,lw=1.1,ls="--")
    ax.grid(axis="x",color="#e1e7ed")
    for k,m in enumerate(models[1:],1):
        r = g.loc[m]
        ax.plot([100*r.lo,100*r.hi],[k,k],lw=2.1,color=colors[k])
        ax.plot(100*r.improvement,k,marker=marks[k],color=colors[k],ms=7)
        t = f"{100*r.improvement:+.2f}   [{100*r.lo:+.2f}, {100*r.hi:+.2f}]"
        ax.text(1.05,k,t,transform=ax.get_yaxis_transform(),va="center",size=10)
    ax.set_yticks([1,2,3],titles[1:])
    ax.set_ylim(3.6,.4)
    ax.set_xlabel("Paired change in mean error (percentage points)")
    ax.text(1.05,1.03,"Estimate   [95% interval]",transform=ax.transAxes,size=10,weight="bold")
    finish(fig,folder,"paired_error","Paired bootstrap over 18 participants, 10,000 draws. An interval crossing zero gives no clear winner.")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    folder = out/"figures"
    folder.mkdir(exist_ok=True)
    for func in [participants,sensors_plot,by_class,matrix_plot,paired_plot]:
        func(out/"main",folder)
