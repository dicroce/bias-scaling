"""Figure 1. Locked and post hoc methods on the same frozen classifiers."""
from pathlib import Path
import json
import matplotlib.pyplot as plt


root = Path(__file__).resolve().parents[1]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.7), sharey=True)
fig.subplots_adjust(left=.06, right=.98, bottom=.13, top=.74, wspace=.17)
styles = [('original','Original','#536577','o'), ('rule','Bias rule','#ad5524','s'),
          ('encoded','Encoded mean*','#515aa1','^'), ('linear','Linear mean*','#007765','D')]
for ax, panel, title in zip(axes, ['synthetic','photo'], ['Shapes   /   10 classifiers','CIFAR-10   /   3 classifiers']):
    scores = json.loads((root/'evidence/posthoc'/f'{panel}.json').read_text())['scores']
    for key, label, color, marker in styles:
        ax.plot(range(3), scores[key]['mean'][:3], color=color, lw=1.8, ms=5, marker=marker,
                label=label, linestyle='--' if key=='encoded' else '-')
    ax.set_title(title,loc='left',color='#142f42',fontsize=11,weight='bold',pad=7)
    ax.set_ylim(0,104)
    ax.set_xlim(-.18,2.18)
    ax.set_yticks([0,25,50,75,100],labels=['0','25','50','75','100%'])
    ax.set_xticks([0,1,2],labels=['Reference','1/8','1/64'])
    ax.grid(axis='y',color='#dae4e6',linewidth=.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5,colors='#405b69',labelsize=9)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,
           frameon=False,fontsize=10,labelcolor='#142f42',borderaxespad=0)
fig.savefig(root/'manuscript/exposure.png',dpi=300)

# Figure 8. Keep the same classifier in the same position across panels.
record = json.loads((root/'evidence/posthoc/synthetic.json').read_text())
rows = record['comparisons']['linear-channel']['per_seed']
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.48))
fig.subplots_adjust(left=.075, right=.985, bottom=.18, top=.79, wspace=.20)
for ax, j, title in zip(axes, [2,3], ['1/64 intensity','Three-exposure mean']):
    values = [row[j] for row in rows]
    colors = ['#007765' if v>0 else '#ad5524' for v in values]
    ax.bar(range(1,11),values,color=colors,width=.65,zorder=2)
    ax.set_title(title,loc='left',color='#142f42',fontsize=11,weight='bold',pad=8)
    ax.set_ylim(-4.2,10.3)
    ax.set_yticks([-4,-2,0,2,4,6,8,10])
    ax.set_xticks(range(1,11))
    ax.set_xlim(.4,10.6)
    ax.grid(axis='y',color='#dae4e6',linewidth=.7)
    ax.axhline(0,color='#536577',lw=.9,zorder=3)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=4,colors='#405b69',labelsize=9)
axes[0].set_ylabel('Difference (points)',fontsize=9,color='#405b69')
fig.savefig(root/'manuscript/paired_exposure.png',dpi=300)
