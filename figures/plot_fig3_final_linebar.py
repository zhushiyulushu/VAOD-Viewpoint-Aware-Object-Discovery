#!/usr/bin/env python3
"""Figure 3, frozen VAOD: three authentic preference-loss traces + five budget bars.

Requires only final staged CSV and JSON files; does not generate simulated data.
Plots and provenance are written to figures/outputs within the chosen repo.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, statistics
from pathlib import Path

SEEDS = [42,7,99]
BUDGETS = [30,50,100,200,300]
PALETTE = ['#DCEEFC','#E4F4F0','#FFECCE']
CANDIDATE_LOSS = ['train_loss','training_loss','loss','mean_loss','avg_loss','total_loss','epoch_loss','pref_loss','preference_loss','soft_ce_loss','cross_entropy','weighted_ce_loss']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def get_curve(p,override=None):
    with p.open(newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if not rows:raise ValueError(f'No CSV rows: {p}')
    cols=list(rows[0].keys())
    col=override if override in cols else next((x for x in CANDIDATE_LOSS if x in cols),None)
    if col is None:
        raise ValueError(f'No recognizable loss column in {p}; CSV columns={cols}. Run --loss-column COLUMN using the genuine training-loss field.')
    ek=next((x for x in ['epoch','epochs','epoch_idx','epoch_index'] if x in cols),None)
    x=[];y=[]
    for i,r in enumerate(rows):
        try:
            y.append(float(r[col]));x.append(float(r[ek]) if ek else i+1)
        except (ValueError,TypeError) as e:
            raise ValueError(f'Non-numeric curve row {i+2} in {p}: {e}')
    if len(x)<10:raise ValueError(f'Curve seems incomplete: {len(x)} rows in {p}')
    print('CURVE',p.name,'column',col,'epochs',len(x),'first',round(y[0],5),'last',round(y[-1],5))
    return x,y,col


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('/root/autodl-tmp/VAOD1/VAOD-GitHub-public-review-20261108'))
    ap.add_argument('--loss-column',default=None,help='Use only if actual CSV loss-column header differs from standard names')
    args=ap.parse_args(); root=args.repo.resolve()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    f,axes=plt.subplots(1,2,figsize=(23.8,9.2),gridspec_kw={'width_ratios':[1.13,1]})
    plt.rcParams['pdf.fonttype']=42
    plt.rcParams['ps.fonttype']=42
    plt.rcParams['font.family']='DejaVu Serif'
    records={'seeds':SEEDS,'budget':BUDGETS,'files':{},'curve_columns':{}}
    sr={}
    for idx,seed in enumerate(SEEDS):
        csvp=root/f'results/training/seed_{seed}/loss_curve.csv'
        jsp=root/f'results/ithor/main/seed_{seed}/summary.json'
        if not csvp.is_file() or not jsp.is_file():raise FileNotFoundError(f'Final data absent: {csvp} or {jsp}')
        x,y,col=get_curve(csvp,args.loss_column)
        # Narrow dark outline keeps very pale manuscript palette visible on white.
        axes[0].plot(x,y,color='#47545F',linewidth=3.8,solid_capstyle='round',zorder=2)
        axes[0].plot(x,y,color=PALETTE[idx],linewidth=2.6,solid_capstyle='round',label=f'Seed {seed}',zorder=3)
        d=json.loads(jsp.read_text(encoding='utf-8'))
        if int(d.get('num_episodes',-1))!=800:raise ValueError(f'Not an 800-episode final test: {jsp}')
        sr[seed]=[100*float(d['S@'+str(b)]) for b in BUDGETS]
        records['files'][str(csvp.relative_to(root))]=sha(csvp)
        records['files'][str(jsp.relative_to(root))]=sha(jsp)
        records['curve_columns'][str(seed)]=col
    axes[0].set_title('(a) Preference-network training loss',fontsize=27,pad=20)
    axes[0].set_xlabel('Training epoch',fontsize=28,labelpad=14)
    axes[0].set_ylabel('Training loss',fontsize=28,labelpad=14)
    axes[0].legend(fontsize=21,loc='upper right',frameon=False)
    axes[0].grid(True,alpha=0.16,linestyle='--')

    means=[statistics.mean(sr[s][i] for s in SEEDS) for i in range(len(BUDGETS))]
    sds=[statistics.stdev(sr[s][i] for s in SEEDS) for i in range(len(BUDGETS))]
    expect=[41.7916667,52.2083333,64.5833333,74.4166667,79.1666667]
    for a,b in zip(means,expect):
        if abs(a-b)>0.03:raise ValueError(f'Mean Success@K differs from frozen test: {means}')
    xpos=list(range(len(BUDGETS)))
    axes[1].bar(xpos,means,width=.7,color=[PALETTE[i%3] for i in xpos],
                edgecolor='#42515B',linewidth=1.8,zorder=3)
    axes[1].errorbar(xpos,means,yerr=sds,fmt='none',ecolor='#42515B',elinewidth=1.7,
                     capsize=5,capthick=1.7,zorder=4)
    axes[1].set_title('(b) Test discovery by action budget',fontsize=27,pad=20)
    axes[1].set_xticks(xpos,[str(b) for b in BUDGETS])
    axes[1].set_xlabel('Action budget (K)',fontsize=28,labelpad=14)
    axes[1].set_ylabel('Success@K (%)',fontsize=28,labelpad=14)
    axes[1].set_ylim(0,100)
    axes[1].grid(axis='y',alpha=.18,linestyle='--')
    for ax in axes:
        ax.tick_params(axis='both',labelsize=23,length=5,width=1.2)
        for spine in ax.spines.values():spine.set_color('#49545C')
        ax.set_axisbelow(True)
    fig=f
    fig.tight_layout(pad=2.4,w_pad=3.2)
    dest=root/'figures/outputs'
    dest.mkdir(parents=True,exist_ok=True)
    stem=dest/'fig3_final_loss_lines_success_bars_28pt'
    fig.savefig(str(stem)+'.pdf',bbox_inches='tight')
    fig.savefig(str(stem)+'.png',dpi=300,bbox_inches='tight')
    plt.close(fig)
    records['means_percent']=means
    records['sample_sd_pp']=sds
    (dest/'fig3_final_data_provenance.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
    for k,m,sd in zip(BUDGETS,means,sds):print(f'CHECK S@{k} {m:.4f}% +/- {sd:.4f} pp')
    print('FINAL_REAL_DATA_FIG3_WRITTEN',stem)

if __name__=='__main__':main()
