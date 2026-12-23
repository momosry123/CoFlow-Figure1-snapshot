"""Render the measured Figure 1 from samples.csv alone. No simulated points."""
import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib import font_manager
from scipy.stats import gaussian_kde

STYLE=[('Compatible','#439D69','o'),('High-Score','#70A9CE','s'),('Conflicting','#FC4569','^')]

def draw(src,base,context=False):
    with src.open(encoding='utf-8') as f: rows=list(csv.DictReader(f))
    def matrix(role):
        return np.array([[float(r[k]) for k in ('x','y','consistency_B')] for r in rows if r['role']==role])
    expected = {"Compatible": (128, .3241), "High-Score": (128, .2117),
                "Conflicting": (32, -.0317)}
    for group, (size, mean) in expected.items():
        scores = matrix(group)[:, 2]
        if len(scores) != size or round(float(scores.mean()), 4) != mean:
            raise ValueError(f"Check the published summary for {group}")
        print(f"{group}: n={len(scores)}, mean={scores.mean():.4f}")
    def label(t,n): return f'{t}  ({n})'
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next(n for n in ['Times New Roman','Liberation Serif','STIXGeneral','DejaVu Serif'] if n in fonts)
    plt.rcParams.update({'font.family':font,'xtick.labelsize':11.6,'ytick.labelsize':11.6,
        'axes.titleweight':'bold','axes.titlesize':17,'axes.titlepad':6,
        'axes.labelweight':'bold','axes.labelsize':17,'pdf.fonttype':42,
        'axes.linewidth':1.05,'xtick.major.size':3.8,'ytick.major.size':3.8,
        'legend.fontsize':11.2,'legend.fancybox':False,'legend.edgecolor':'#c5c5c5',
        'legend.framealpha':.93,'legend.borderpad':.32,'legend.labelspacing':.18,
        'legend.handlelength':1.38,'legend.handletextpad':.45,'legend.borderaxespad':.46,
        'axes.axisbelow':True,'axes.grid':True, 'grid.color':'#858585','grid.alpha':.25,'grid.linewidth':.62})
    fig,(ax,bx)=plt.subplots(2,1,figsize=(6.25,7.64))
    fig.subplots_adjust(left=.133,right=.973,top=.948,bottom=.086,hspace=.428)
    ax.set_title('Gradient Flow Clustering')
    ax.set_xlabel('Projected Gradient Dimension 1',labelpad=3)
    ax.set_ylabel('Projected Gradient Dimension 2',labelpad=5)
    bx.set_title('Consistency Distribution')
    bx.set_ylabel('Density',labelpad=6)
    bx.set_xlabel('Gradient Consistency Score',labelpad=4)
    bx.set_xlim(-1,1)
    bx.set_xticks(np.arange(-1,1.01,.25))
    bx.xaxis.set_major_formatter(mt.FuncFormatter(lambda x,_: mt.Formatter.fix_minus(f'{x:.2f}')))
    if context:
        x,y,_=matrix('Other candidate').T
        ax.scatter(x,y,c='#929aa2',s=12,alpha=.36,linewidths=0,label=f'Other  ({len(x)})')
    grid=np.linspace(-1,1,1001)
    bounds=np.linspace(-1,1,37)
    for n,(role,color,marker) in enumerate(STYLE):
        x,y,vals=matrix(role).T
        assert (np.abs(vals)<=1+1e-6).all()
        ax.scatter(x,y,marker=marker,color=color,s=(32,30,36)[n],alpha=(.75,.65,.79)[n],
                   edgecolors='white',linewidths=.34,label=label(role,len(x)),zorder=[3,2,4][n])
        bx.hist(vals,bins=bounds,density=True,color=color,alpha=.235,edgecolor='none',label=label(role,len(x)))
        bx.plot(grid,gaussian_kde(vals)(grid),color=color,lw=2.14)
        bx.axvline(vals.mean(),ls='--',lw=1.02,color=color,alpha=.97)
    ax.xaxis.set_major_locator(mt.MaxNLocator(6,steps=[1,2,5,10],integer=True))
    ax.yaxis.set_major_locator(mt.MultipleLocator(5))
    ax.margins(x=.045,y=.08)
    left,right=ax.get_xlim(); bottom,top=ax.get_ylim()
    # Keep the legend clear of the data without hiding any point.
    ax.set_ylim(bottom,max(top+1.8,21.2))
    ax.legend(loc='upper right')
    bx.set_ylim(bottom=0)
    bx.legend(loc='upper left',fontsize=12)
    fig.savefig(base.with_suffix('.png'),dpi=360,facecolor='white')
    fig.savefig(base.with_suffix('.pdf'),metadata={'Title':'Gradient compatibility on Alpaca | Qwen2.5-7B',
        'Subject':'Independent gradient probe, disjoint reference sets A and B. Dashed lines denote means.'})
    plt.close(fig)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=Path('samples.csv'))
    ap.add_argument('--base',type=Path,default=Path('redrawn'))
    ap.add_argument('--context',action='store_true')
    a=ap.parse_args()
    draw(a.source,a.base,a.context)
