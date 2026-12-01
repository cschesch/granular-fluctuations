#!/usr/bin/env python3
"""Figures and merged diagnostics table for the revised Monte Carlo appendix.

Consumes run_design results, never runs estimators or edits manuscript files.
"""
from __future__ import annotations
import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from mgp_core import OUTPUT_DIR as OUT, RUN_OUTPUT_CACHE as CACHE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import norm

METHODS=('normal','bootstrap','gradient_bootstrap','subsampling')
LABELS={'normal':'Normal','bootstrap':'Naive bootstrap',
        'gradient_bootstrap':'Derivative bootstrap','subsampling':'Subsampling'}
COLORS={'normal':'tab:red','bootstrap':'tab:orange',
        'gradient_bootstrap':'tab:blue','subsampling':'tab:green'}
MARKERS={'normal':'^','bootstrap':'s','gradient_bootstrap':'o','subsampling':'D'}
TGRID=(50,100,250,1000,2500,10000)


def load_simulations(path):
    """Require results produced with the current solver acceptance checks."""
    from inference_mc import POP_CACHE_VERSION
    from run_inference_mc import CACHE_VERSION

    with path.open('rb') as handle:
        data=pickle.load(handle)
    expected=dict(cache_version=CACHE_VERSION,population_cache_version=POP_CACHE_VERSION)
    if any(data.get('meta',{}).get(key)!=version for key,version in expected.items()):
        raise ValueError(
            f"{path} predates the current solver checks. Rerun run_inference_mc.py "
            "to regenerate this bundle before plotting; the existing file has been retained.")
    return data


def setup():
    plt.style.use('default')
    plt.rcParams.update({'font.size':12,'axes.titlesize':13,'legend.fontsize':10,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})


def save(fig,stem):
    fig.tight_layout()
    fig.savefig(OUT/f'{stem}.pdf',dpi=220,bbox_inches='tight')
    plt.close(fig)
    print(OUT/f'{stem}.pdf',flush=True)


def frames(results):
    rows=pd.DataFrame([r['row'] for r in results])
    rows['label']=rows['label'].str.replace('Non-regular redraw','Non-regular',regex=False)
    cov=pd.DataFrame([c for r in results for c in r.get('coverage',[])])
    if not cov.empty:
        extra=[c for c in ('r','T','rho','regular','delta_scale','gamma_bar0') if c not in cov]
        cov=cov.merge(rows[['design',*extra]],on='design',how='left',validate='many_to_one')
    draws={r['row']['design']:np.asarray(r['standardized']) for r in results if 'standardized' in r}
    return rows,cov,draws


def regimes(rows,meta):
    pairs=[]
    for regular,key in ((True,'regular_r'),(False,'nonregular_r')):
        r=meta.get(key)
        if r is None:
            selected=rows[rows.regular.astype(bool).eq(regular)]
            if selected.empty:
                raise ValueError(f'No {key} in sweep; provide meta explicitly')
            r=int(selected.r.iloc[0])
        pairs.append((int(r),regular))
    return pairs


def panel_label(index,regular):
    return f"({'a' if index==0 else 'b'}) {'Regular case' if regular else 'Non-regular case'}"


def t_axis(ax):
    ax.set_xscale('log')
    ax.set_xticks(TGRID,[f'{t:,}' for t in TGRID],fontsize=10)
    ax.minorticks_off()
    ax.set_xlabel('T')


def coverage(results,meta):
    rows,cov,_=frames(results)
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.1),sharey=True)
    for j,(ax,(r,regular)) in enumerate(zip(axes,regimes(rows,meta))):
        for method in METHODS:
            d=cov[cov.r.eq(r)&cov.regular.eq(regular)&cov.method.eq(method)].sort_values('T')
            ax.plot(d['T'],d.cover_upper_estimand,
                    color=COLORS[method],marker=MARKERS[method],ms=4.4,lw=1.6,label=LABELS[method])
        ax.axhline(.95,color='black',lw=1,ls='--')
        t_axis(ax); ax.set_ylim(0,1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_title(panel_label(j,regular))
    axes[0].set_ylabel(r'Coverage of $\tilde\gamma$ by the 95% UCL')
    axes[0].legend(loc='lower right',ncol=1)
    save(fig,'mc_new_coverage')
    return rows, cov


def preferred(rows,cov):
    """Use the block derivative bootstrap for serially dependent designs."""
    selected=[]
    for row in rows.itertuples():
        method='block_gradient_bootstrap' if row.rho else 'gradient_bootstrap'
        one=cov[cov.design.eq(row.design)&cov.method.eq(method)]
        if len(one)!=1:
            raise ValueError(f'{row.design}: missing {method}')
        selected.append(one.iloc[0][['design','cover_upper_estimand','cover_upper_truth','median_upper']])
    return rows.merge(pd.DataFrame(selected),on='design',validate='one_to_one')


def designs(results):
    rows,cov,_=frames(results)
    d=preferred(rows,cov)
    pos=np.arange(len(d))
    fig,axes=plt.subplots(1,3,figsize=(12.7,max(5.6,.30*len(d)+1.2)),sharey=True,
                          gridspec_kw={'width_ratios':[1,1,1]})
    for ax,col,title in zip(axes[:2],('cover_upper_estimand','cover_upper_truth'),
                            (r'(a) Coverage of $\tilde\gamma$',r'(b) Coverage of $\bar\gamma$')):
        ax.scatter(d[col],pos,color='tab:blue',s=27,zorder=3,clip_on=False)
        ax.axvline(.95,color='black',ls='--',lw=1)
        ax.set_xlim(.70,1.)
        ax.set_xticks(np.arange(.70,1.001,.05))
        ax.set_xlabel('Coverage of the 95% UCL',fontsize=13)
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_title(title,fontsize=14)
    ax=axes[2]
    for i,row in enumerate(d.itertuples()):
        ax.plot([row.gamma0,row.median_upper],[i,i],color='.7',lw=1.1,zorder=1)
    # Larger diamond underneath the smaller circle: coincident values remain visible.
    ax.scatter(d.gamma0,pos,color='tab:green',marker='D',s=53,zorder=3,
               label=r'Full-panel ceiling $\bar\gamma$')
    ax.scatter(d.median_upper,pos,color='lightskyblue',marker='o',s=35,zorder=4,
               label='Median 95% UCL')
    ax.scatter(d.gamma_bar0,pos,color='tab:blue',marker='o',s=28,zorder=5,
               label=r'Grouped ceiling $\tilde\gamma$')
    ax.set_xlim(0,.15)
    ax.set_xticks(np.arange(0,.151,.03))
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_xlabel('Share of aggregate variance',fontsize=13)
    ax.set_title('(c) Ceilings and median UCL',fontsize=14)
    handles,labels=ax.get_legend_handles_labels()
    ax.legend([handles[i] for i in (0,2,1)],[labels[i] for i in (0,2,1)],
              loc='lower right',fontsize=9)
    axes[0].set_yticks(pos,d.label,fontsize=13)
    axes[0].set_ylim(len(d)-.4,-.6)
    for ax in axes:
        ax.grid(axis='x',color='.9',lw=.6)
        ax.set_axisbelow(True)
    save(fig,'mc_new_designs')
    return d


def qq(results,meta):
    rows,_,draws=frames(results)
    # Normalize by the realized MC standard deviation, retaining population centering.
    # This avoids selecting an arbitrary dual-branch variance at a nonregular point.
    for result in results:
        if 'share' in result:
            values=np.asarray(result['share'])
            draws[result['row']['design']]=(values-result['row']['gamma_bar0'])/values.std(ddof=1)
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.2),sharey=True)
    for j,(ax,(r,regular)) in enumerate(zip(axes,regimes(rows,meta))):
        for t,color in ((100,'tab:orange'),(1000,'tab:blue'),(10000,'tab:green')):
            name=rows[rows.r.eq(r)&rows.regular.eq(regular)&rows['T'].eq(t)].design.iloc[0]
            z=np.sort(draws[name]); quantiles=norm.ppf((np.arange(len(z))+.5)/len(z))
            ax.plot(quantiles,z,'o',ms=2.5,alpha=.8,color=color,label=f'$T={t:,}$')
        lim=4
        ax.plot([-lim,lim],[-lim,lim],color='black',ls='--',lw=1)
        ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim)
        ax.set_xlabel('Standard normal quantile')
        ax.set_title(panel_label(j,regular))
        ax.legend(loc='upper left')
    axes[0].set_ylabel(r'$(\hat{\tilde\gamma}-\tilde\gamma)/s_{\mathrm{MC}}$')
    save(fig,'mc_new_limit_law')


def bias(results,meta):
    rows,_,_=frames(results)
    fig,ax=plt.subplots(figsize=(7.2,4.3))
    for r,regular in regimes(rows,meta):
        d=rows[rows.r.eq(r)&rows.regular.eq(regular)].sort_values('T')
        color='tab:green' if regular else 'tab:red'
        label='Regular case' if regular else 'Non-regular case'
        ax.plot(d['T'],100*d.bias.abs(),color=color,marker='o' if regular else 's',lw=1.7,label=label)
        power=1 if regular else .5
        anchor=float(d.bias.abs().iloc[0])
        t0=float(d['T'].iloc[0])
        grid=d['T'].to_numpy(float)
        ax.plot(grid,100*anchor*(t0/grid)**power,color=color,ls='--',lw=1,
                label=r'$T^{-1}$' if regular else r'$T^{-1/2}$')
    t_axis(ax); ax.set_yscale('log')
    ax.set_ylabel('Absolute bias (percentage points)')
    ax.legend(ncol=2)
    save(fig,'mc_new_bias')


def tolerance(sweep_results,delta_results,meta):
    rows,cov,_=frames([*sweep_results,*delta_results])
    grad=cov[cov.method.eq('gradient_bootstrap')]
    d=rows.merge(grad[['design','cover_upper_estimand','median_upper']],on='design')
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.2))
    styles={.5:(':','v'),1.:('-','o'),2.:('--','^')}
    for r,regular in regimes(rows,meta):
        color='tab:green' if regular else 'tab:red'
        for c,(style,marker) in styles.items():
            selected=d[d.r.eq(r)&d.regular.eq(regular)&np.isclose(d.delta_scale,c)].sort_values('T')
            label=rf'{"Regular" if regular else "Non-regular"}, $c={c:g}$'
            for ax,col in zip(axes,('cover_upper_estimand','median_upper')):
                ax.plot(selected['T'],selected[col],color=color,ls=style,marker=marker,ms=3.5,lw=1.4,label=label)
    axes[0].axhline(.95,color='black',ls='--',lw=1)
    axes[0].set_ylabel(r'Coverage of $\tilde\gamma$')
    axes[0].set_title('(a) Coverage of the 95% UCL')
    axes[0].margins(y=.08)
    ceilings=rows[['regular','gamma_bar0']].drop_duplicates()
    for row in ceilings.itertuples():
        label=('Regular' if row.regular else 'Non-regular')+' ceiling'
        axes[1].axhline(row.gamma_bar0,color='black',ls='--',lw=1.2,label=label)
    axes[1].set_ylim(bottom=0)
    axes[1].set_ylabel('Median 95% UCL')
    axes[1].set_title('(b) Reported ceiling')
    for ax in axes:
        t_axis(ax)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    axes[0].legend(ncol=2,loc='lower right',fontsize=9)
    handles,labels=axes[1].get_legend_handles_labels()
    order=(0,1,2,6,3,4,5,7)
    axes[1].legend([handles[i] for i in order],[labels[i] for i in order],
                   loc='lower left',ncol=2,fontsize=9)
    save(fig,'mc_new_delta')
    return d


def write_simulation_statistics(sweep, coverage_rows, design_rows, tolerance_rows, main_results, meta):
    """Record the quantities discussed alongside the simulation exhibits."""
    coverage_rows = coverage_rows[coverage_rows.method.isin(METHODS)]
    coverage = coverage_rows.pivot(
        index=["regular", "T"], columns="method", values="cover_upper_estimand"
    ).rename(columns=LABELS)
    moments = sweep.set_index(["regular", "T"])[["skew", "bias", "bias_se"]].rename(
        columns={"bias": "Bias (pp)", "bias_se": "Bias MC SE (pp)"}
    )
    moments[["Bias (pp)", "Bias MC SE (pp)"]] *= 100
    methods = [LABELS[method] for method in METHODS]
    coverage = moments.join(coverage[methods] * 100).reset_index()
    coverage["regular"] = coverage["regular"].map({True: "Regular", False: "Non-regular"})
    coverage = coverage.rename(columns={"regular": "Population"})
    nonregular = sweep.loc[~sweep.regular].sort_values("T")
    slope = np.polyfit(np.log(nonregular["T"]), np.log(nonregular.bias.abs()), deg=1)[0]

    tolerance = tolerance_rows[tolerance_rows["T"].ge(1000)]
    median_limits = tolerance.groupby(["regular", "T"]).median_upper.agg(["min", "max"])
    regular = tolerance_rows[tolerance_rows["T"].ge(100) & tolerance_rows.regular]

    design_summary = design_rows[[
        "design", "gamma0", "gamma_bar0", "median_upper", "bias",
        "cover_upper_estimand", "cover_upper_truth",
    ]].copy()
    for column in design_summary.columns.drop("design"):
        design_summary[column] *= 100
    design_summary = design_summary.rename(columns={
        "gamma0": "Full ceiling", "gamma_bar0": "Grouped ceiling",
        "median_upper": "Median UCL", "bias": "Bias (pp)",
        "cover_upper_estimand": "Grouped coverage", "cover_upper_truth": "Full coverage",
    })
    _, serial, _ = frames(main_results)
    ar60 = serial[serial.design.eq("ar60")].set_index("method")
    replicates = int(meta["replications"])
    coverage_mcse = 100 * np.sqrt(0.95 * 0.05 / replicates)

    lines = [
        "Monte Carlo analysis",
        f"Replications per design: {replicates:,}",
        f"Bootstrap draws per replication: {int(meta['bootstrap_draws']):,}",
        f"Monte Carlo standard error at 95% coverage: {coverage_mcse:.3f} pp",
        "",
        "Coverage of the grouped ceiling by each method's 95% upper limit (%)",
        coverage.to_string(index=False, float_format=lambda x: f"{x:.3f}"),
        f"Non-regular bias: slope of log absolute bias on log T: {slope:.3f}",
        "",
        "Sensitivity across designs (percent unless indicated)",
        design_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"),
        f"AR(1) with rho=0.6, iid derivative coverage: {ar60.loc['gradient_bootstrap', 'cover_upper_estimand']:.3%}",
        f"AR(1) with rho=0.6, moving-block derivative coverage: {ar60.loc['block_gradient_bootstrap', 'cover_upper_estimand']:.3%}",
        "",
        f"Maximum range of median UCLs across tolerances for T >= 1000: "
        f"{100 * (median_limits['max'] - median_limits['min']).max():.3f} pp",
        f"Minimum coverage across tolerances in the regular population for T >= 100: "
        f"{regular.cover_upper_estimand.min():.3%}",
    ]
    (OUT / "inference_mc_text_results.txt").write_text("\n".join(lines) + "\n")


def write_table(d):
    assert np.array_equal(d.reps.to_numpy(),d.reps_resampling.to_numpy())
    lines=['% Generated by code/plot_inference_mc.py; do not edit.',
           f'% Paired replications per method and design: {int(d.reps.iloc[0])}.',
           r'{\footnotesize\setlength{\tabcolsep}{2pt}',
           r'\begin{tabular*}{\textwidth}{@{}l@{\extracolsep{\fill}}rrcrrrrrr@{}}',
           r'\toprule',
           r'Design & $\bar\gamma$ & $\tilde\gamma$ & Regular & Bias (pp) & SD (pp) & Skew & Ex. kurt. & Coverage of $\tilde\gamma$ & Coverage of $\bar\gamma$\\',
           r'\midrule']
    for row in d.itertuples():
        regular=r'$\checkmark$' if row.regular else ''
        lines.append(f'{row.label} & {100*row.gamma0:.2f} & {100*row.gamma_bar0:.2f} & '
                     f'{regular} & {100*row.bias:+.2f} & {100*row.sd_share:.2f} & '
                     f'{row.skew:+.2f} & {row.excess_kurtosis:+.2f} & '
                     f'{100*row.cover_upper_estimand:.1f} & {100*row.cover_upper_truth:.1f}'+r'\\')
    lines += [r'\bottomrule',r'\end{tabular*}}']
    (OUT/'table_mc_new_tabular.tex').write_text('\n'.join(lines)+'\n')


def compustat():
    from mgp_core import subsampling_summary
    row=pd.read_pickle(CACHE/'compustat_qtr_summary.pkl').iloc[0]
    estimate=float(row.mgp_share)
    sub=row
    if pd.isna(row.get('subsample_p05',np.nan)):
        sub=subsampling_summary(pd.read_pickle(CACHE/'compustat_qtr_draws_subsampling.pkl'),estimate,int(row['T']))
    specs=[('Normal approximation',estimate-1.6448536269514722*row.se_share,row.normal_ucl95),
           ('Naive bootstrap',row.bootstrap_p05,row.bootstrap_p95),
           ('Block naive bootstrap',row.moving_block_bootstrap_p05,row.moving_block_bootstrap_p95),
           ('Derivative bootstrap',row.gradient_bootstrap_p05,row.gradient_bootstrap_p95),
           ('Block derivative bootstrap',row.moving_block_gradient_bootstrap_p05,row.moving_block_gradient_bootstrap_p95),
           ('Subsampling',sub['subsample_p05'],sub['subsample_p95'])]
    fig,ax=plt.subplots(figsize=(7.8,3.6))
    for i,(label,low,high) in enumerate(specs):
        ax.hlines(i,100*low,100*high,color='tab:blue',lw=2)
        ax.vlines([100*low,100*high],i-.12,i+.12,color='tab:blue',lw=1.2)
        ax.scatter(100*estimate,i,color='tab:blue',s=30,zorder=4)
    ax.axvline(100*estimate,color='.5',lw=.8,ls=':',zorder=1)
    ax.set_yticks(np.arange(len(specs)),[s[0] for s in specs])
    ax.set_ylim(len(specs)-.45,-.55)
    ax.set_xlim(0,max(s[2] for s in specs)*100*1.06)
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_xlabel('Granularity ceiling')
    save(fig,'mc_new_compustat_intervals')
    lines = [
        f"Quarterly Compustat sales (N={int(row.N)}, T={int(row['T'])}, M={int(row.M)})",
        f"Granularity ceiling: {estimate:.4%}",
        "90% intervals (upper endpoints are one-sided 95% upper limits)",
        *(f"{label}: [{low:.4%}, {high:.4%}]" for label, low, high in specs),
    ]
    directional_bias = row.get("moving_block_directional_bias", np.nan)
    if np.isfinite(directional_bias):
        lines.append(f"Mean moving-block directional draw divided by sqrt(T): {100 * directional_bias:.4f} pp")
    else:
        lines.append("Rerun the quarterly estimator to record the moving-block directional bias.")
    (OUT / "compustat_inference_text_results.txt").write_text("\n".join(lines) + "\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=CACHE/'mc_new_results.pkl')
    section = parser.add_mutually_exclusive_group()
    section.add_argument('--compustat-only', action='store_true')
    section.add_argument('--simulation-only', action='store_true')
    args=parser.parse_args(); setup()
    if args.compustat_only:
        compustat(); return
    data=load_simulations(args.input)
    meta=data.get('meta',{})
    sweep, coverage_rows = coverage(data['sweep'], meta)
    merged=designs(data['main'])
    qq(data['sweep'],meta)
    bias(data['sweep'],meta)
    tolerance_rows = tolerance(data['sweep'], data['delta'], meta)
    write_table(merged)
    write_simulation_statistics(sweep, coverage_rows, merged, tolerance_rows, data["main"], meta)
    if not args.simulation_only:
        compustat()

if __name__=='__main__':
    main()
