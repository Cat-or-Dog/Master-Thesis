"""Post-processing for the Gaussian geoadditive package (place beside model.py).

Empirical equal-tail intervals from joint posterior draws. Large latent draw
matrices spill to a temporary disk file; summaries are evaluated in batches.
No dense N x N covariance or full draws x observations matrix is constructed.
"""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import re
import warnings

import numpy as np
import pandas as pd

from .posterior import posterior_weights, summarize_theta


def _summary(draws, level):
    """Rows are posterior draws, columns are quantities to summarize."""
    a = np.asarray(draws)
    tail = (1 - level) / 2
    lo, med, hi = np.quantile(a, [tail, .5, 1-tail], axis=0)
    return pd.DataFrame(dict(mean=a.mean(axis=0), sd=a.std(axis=0, ddof=1),
                             lower=lo, median=med, upper=hi))


def _truth(df, name):
    if name is None or name not in df:
        return None
    a = df[name].to_numpy(dtype=float, copy=True)
    if np.isinf(a).any():
        raise ValueError(f"Infinite benchmark values in {name}")
    return a


def _metric(name, truth, summary, level, kind):
    if truth is None:
        return None
    truth = np.asarray(truth, dtype=float)
    valid = np.isfinite(truth)
    if not valid.any():
        return None
    s = summary.loc[valid]
    y = truth[valid]
    e = s['mean'].to_numpy() - y
    covered = (s['lower'].to_numpy() <= y) & (y <= s['upper'].to_numpy())
    return dict(target=name, interval_type=kind, n=len(y),
                RMSE=np.sqrt(np.mean(e**2)), MAE=np.mean(np.abs(e)),
                bias=np.mean(e), coverage=np.mean(covered),
                nominal_coverage=level,
                mean_width=np.mean(s['upper']-s['lower']))


def _add_summary(df, name, summary, truth=None):
    for key in summary:
        df[f'{name}_{key}'] = summary[key].to_numpy()
    if truth is not None:
        df[f'{name}_true'] = truth
        df[f'{name}_covered'] = np.where(np.isfinite(truth),
            (truth >= summary['lower'].to_numpy()) & (truth <= summary['upper'].to_numpy()),
            np.nan)


def _safe(name):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(name))


def analyze_run(model, results, *, df=None, timing=None, output_dir=None,
                n_draws=2000, seed=2026, level=.95, n_grid=200,
                center=True, true_linear=None, true_nonlinear=None,
                true_signal='signal', true_spatial='spatial',
                true_intercept='intercept', region=None,
                plots=True, diagnostics=True, show=False, verbose=True,
                memory_mb=128, scratch_dir=None):
    """Analyze a completed fit, without modifying its model or results.

    df must be in the original fitting order. Benchmarks are optional columns.
    true_linear / true_nonlinear map covariate names to raw component columns.
    Raw nonlinear columns are assumed to contain TOTAL effects (slope + smooth).
    center=True centers total nonlinear effects over observations draw by draw
    and transfers the shift to the intercept; benchmarks use the same convention.
    The beta_summary slopes remain the original model's slope parameters.
    memory_mb is a draw-storage and batching target, not a total RAM limit.
    scratch_dir controls where temporary disk-backed draws are written.
    Returns tables, curves, evidence and output paths; saves only if requested.
    """
    if (not isinstance(n_draws, (int, np.integer)) or n_draws < 2 or
        not isinstance(n_grid, (int, np.integer)) or n_grid < 2 or
        not 0 < level < 1 or not np.isfinite(memory_mb) or memory_mb <= 0):
        raise ValueError('Require n_draws >= 2, n_grid >= 2, 0 < level < 1, memory_mb > 0')
    if timing is not None and 'fingerprint' in timing and timing['fingerprint'] != model.fingerprint():
        raise ValueError('Timing belongs to a different model')
    samples = np.asarray(results.samples)
    if samples.ndim != 2 or samples.shape[1] != model.ndim:
        raise ValueError('Results hyperparameter dimension does not match model')
    if df is None:
        df = pd.DataFrame({model.response: model.y})
        for j, name in enumerate(model.beta_names[1:], 1):
            df[name] = model.Z[:, j].toarray().ravel()
    else:
        df = df.reset_index(drop=True).copy()
    if len(df) != model.n or not np.array_equal(df[model.response].to_numpy(dtype=float), model.y):
        raise ValueError('df must contain the same observations in fitting order')
    for j, name in enumerate(model.beta_names[1:], 1):
        if not np.array_equal(df[name].to_numpy(dtype=float), model.Z[:, j].toarray().ravel()):
            raise ValueError(f'Covariate {name} differs from fitted data/order')
    # Verify an explicitly named region column, or recognized raw ID if present.
    if region is not None or 'ID' in df:
        loc = model.spatial.locate(df, region if region is not None else 'ID')
        if not np.array_equal(loc, model.obs_region):
            raise ValueError('Spatial IDs differ from fitting order')
    pure = [name for name in model.beta_names[1:] if name not in model.splines]
    linear_cols = {name: (f'linear_{name}' if f'linear_{name}' in df else
                         'linear' if len(pure)==1 else None) for name in pure}
    linear_cols.update(true_linear or {})
    nonlinear_cols = {name: f'nonlinear_{name}' for name in model.splines}
    nonlinear_cols.update(true_nonlinear or {})
    if set(linear_cols) != set(pure) or set(nonlinear_cols) != set(model.splines):
        raise ValueError('Truth mapping keys must match the corresponding model effects')
    out = None if output_dir is None else Path(output_dir)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    if scratch_dir is not None:
        Path(scratch_dir).mkdir(parents=True, exist_ok=True)

    w = posterior_weights(results)
    evidence = dict(logz=float(results.logz[-1]), logzerr=float(results.logzerr[-1]),
                    posterior_ess=float(1 / np.sum(w*w)),
                    ncall=int(np.sum(results.ncall)) if hasattr(results, 'ncall') else None)
    evidence['formatted'] = f"ln Z = {evidence['logz']:.6f} ± {evidence['logzerr']:.6f}"
    if verbose:
        print(evidence['formatted'])
    theta_summary = summarize_theta(model, results, level=level)
    rng = np.random.default_rng(seed)
    predictive_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    ids = np.sort(rng.choice(len(w), size=n_draws, replace=True, p=w))
    noise_sd = np.sqrt(samples[ids, model.theta_names.index('sigma2')])
    budget = int(memory_mb * 1024**2)
    draw_bytes = n_draws * model.N * 8
    # Leave space for quantile work arrays and predictive simulations.
    block = max(1, min(4096, budget // (8 * n_draws * (8 + len(pure) + len(model.splines)))))
    metrics, curves, plot_paths, plot_errors = [], {}, {}, []
    obs = pd.DataFrame({'y': model.y, 'region_id': model.spatial.ids.take(model.obs_region)})
    regions = model.spatial.table()
    raw_truth = {name: _truth(df, col) for name, col in nonlinear_cols.items()}
    raw_shifts = {name: (float(np.mean(t)) if t is not None and np.isfinite(t).all() else None)
                  for name, t in raw_truth.items()}
    if center:
        # Missing values make the complete-observation centering reference unknown.
        for name, t in raw_truth.items():
            if t is not None and raw_shifts[name] is None:
                raise ValueError(f'Centering requires complete benchmark {nonlinear_cols[name]}')
    intercept_truth = _truth(df, true_intercept)
    if center and intercept_truth is not None:
        if all(v is not None for v in raw_shifts.values()):
            intercept_truth += sum(raw_shifts.values())
        else:
            intercept_truth = None
    signal_truth = _truth(df, true_signal)
    spatial_truth = _truth(df, true_spatial)
    if spatial_truth is not None:
        raw_by_region = pd.DataFrame({'i':model.obs_region,'truth':spatial_truth}).groupby('i')['truth']
        spread = raw_by_region.max() - raw_by_region.min()
        if (spread > 1e-8 * (1 + raw_by_region.max().abs())).any():
            raise ValueError('Raw spatial truth differs within the same region')
        region_truth = raw_by_region.first().reindex(np.arange(model.spatial.g)).to_numpy()
    else:
        region_truth = None

    def record(name, truth, summary, kind='credible'):
        row = _metric(name, truth, summary, level, kind)
        if row is not None:
            metrics.append(row)

    with TemporaryDirectory(prefix='geoadditive_analysis_', dir=scratch_dir) as tmp:
        disk = draw_bytes > budget // 2
        draws = (np.memmap(Path(tmp)/'latent.dat', dtype='float64', mode='w+',
                           shape=(n_draws, model.N)) if disk else
                 np.empty((n_draws, model.N)))
        try:
            last = -1
            for i, index in enumerate(ids):
                if index != last:
                    conditional = model.conditional(samples[index])
                    last = index
                draws[i] = conditional.draw(rng)
            if disk:
                draws.flush()
            # Keep only the small nonspatial block in RAM (usual spline setting).
            small = np.array(draws[:, :model.gamma.start], copy=True)
            beta = small[:, :model.p].copy()
            shifts = {}
            for name, term in model.splines.items():
                if center:
                    xbar = float(df[name].mean())
                    bbar = np.asarray(model.Z[:, term.coef].mean(axis=0)).ravel()
                    shifts[name] = small[:, term.coef] @ bbar + beta[:, term.slope]*xbar
                    beta[:, 0] += shifts[name]
                else:
                    shifts[name] = np.zeros(n_draws)
            beta_summary = _summary(beta, level)
            beta_summary.index = pd.Index(model.beta_names, name='parameter')
            beta_summary['parameterization'] = 'total-centered' if center else 'original'
            if intercept_truth is not None:
                valid = intercept_truth[np.isfinite(intercept_truth)]
                if len(valid) and np.allclose(valid, valid[0]):
                    record('intercept', np.array([valid[0]]), beta_summary.iloc[[0]].reset_index(drop=True))
            # Spatial marginals, in region order (including unobserved areas).
            chunks = []
            for start in range(0, model.spatial.g, block):
                end = min(start+block, model.spatial.g)
                chunks.append(_summary(draws[:, model.gamma.start+start:model.gamma.start+end], level))
            gamma_summary = pd.concat(chunks, ignore_index=True)
            _add_summary(regions, 'gamma', gamma_summary, region_truth)
            record('spatial', region_truth, gamma_summary)
            # Observation-level quantities, blockwise. Retain summaries, not draws.
            batches = {}
            for start in range(0, model.n, block):
                end = min(start+block, model.n)
                sl = slice(start,end)
                gamma = np.asarray(draws[:, model.gamma.start + model.obs_region[sl]])
                eta = (model.Z[sl, :model.gamma.start] @ small.T).T + gamma
                pred = eta + predictive_rng.standard_normal(eta.shape)*noise_sd[:, None]
                vals = {'eta':eta, 'predictive':pred, 'spatial':gamma}
                for name in pure:
                    j = model.beta_names.index(name)
                    vals[f'linear_{name}'] = beta[:, j,None] * df[name].to_numpy()[sl]
                if pure:
                    vals['linear'] = sum(vals[f'linear_{name}'] for name in pure)
                for name, term in model.splines.items():
                    smooth = (model.Z[sl, term.coef] @ small[:,term.coef].T).T
                    total = smooth + beta[:, term.slope,None]*df[name].to_numpy()[sl]
                    vals[f'total_{name}'] = total - shifts[name][:,None]
                for name, a in vals.items():
                    batches.setdefault(name, []).append(_summary(a,level))
            truth_map = {'eta':signal_truth, 'predictive':model.y, 'spatial':spatial_truth}
            truth_map.update({f'linear_{n}':_truth(df,c) for n,c in linear_cols.items()})
            truth_map.update({f'total_{n}': (t-raw_shifts[n] if center and t is not None else t)
                              for n,t in raw_truth.items()})
            if len(pure)>1:
                truth_map['linear'] = _truth(df,'linear')
                if truth_map['linear'] is None and all(truth_map[f'linear_{n}'] is not None for n in pure):
                    truth_map['linear'] = sum(truth_map[f'linear_{n}'] for n in pure)
            for name, parts in batches.items():
                s = pd.concat(parts,ignore_index=True)
                if name == 'predictive':
                    # E[Y_rep|y] = E[eta|y]; avoid additional noise in point metrics.
                    s['mean'] = pd.concat(batches['eta'],ignore_index=True)['mean']
                truth = truth_map.get(name)
                _add_summary(obs,name,s,truth)
                if name != 'spatial':
                    record({'eta':'signal','predictive':'observed_Y'}.get(name,name), truth,s,
                           'predictive (in-sample)' if name=='predictive' else 'credible')
            obs['residual'] = model.y - obs['eta_mean']
            # Grid curves: interval for TOTAL effect (joint slope + smooth).
            for name in (*pure, *model.splines):
                x = df[name].to_numpy(dtype=float)
                grid = np.linspace(x.min(),x.max(),n_grid)
                j = model.beta_names.index(name)
                term = model.splines.get(name)
                parts = []
                for start in range(0,n_grid,block):
                    u = grid[start:start+block]
                    a = beta[:,j,None]*u
                    if term is not None:
                        a += (term.design(u) @ small[:,term.coef].T).T
                        a -= shifts[name][:,None]
                    parts.append(_summary(a,level))
                curve = pd.concat(parts,ignore_index=True)
                curve.insert(0,'x',grid)
                truth = truth_map.get(f'total_{name}' if term is not None else f'linear_{name}')
                benchmark = None if truth is None else pd.DataFrame({'x':x,'true':truth}).sort_values('x')
                curves[name] = {'posterior':curve,'benchmark':benchmark,
                                'kind':'nonlinear total' if term is not None else 'linear'}
        finally:
            if isinstance(draws,np.memmap):
                draws.flush()
                draws._mmap.close()  # close before TemporaryDirectory cleanup on Windows
            del draws

    fit_metrics = pd.DataFrame(metrics,columns=['target','interval_type','n','RMSE','MAE','bias',
                                                'coverage','nominal_coverage','mean_width'])
    tables = {'evidence':pd.DataFrame([evidence]), 'theta_summary':theta_summary,
              'beta_summary':beta_summary,'fit_metrics':fit_metrics,
              'observations':obs,'spatial_summary':regions}
    if timing is not None:
        tables['timing'] = pd.DataFrame([{k:v for k,v in timing.items()
                                         if isinstance(v,(str,int,float,bool,np.number))}])
    if out is not None:
        for name, table in tables.items():
            table.to_csv(out/f'{name}.csv', index=name in {'theta_summary','beta_summary'})
        for name, entry in curves.items():
            entry['posterior'].to_csv(out/f'curve_{_safe(name)}.csv',index=False)
            if entry['benchmark'] is not None:
                entry['benchmark'].to_csv(out/f'raw_{_safe(name)}.csv',index=False)
    if (plots or diagnostics) and out is None and not show:
        warnings.warn('No output_dir and show=False: plots are not retained.', RuntimeWarning)
    if (plots or diagnostics) and (out is not None or show):
        import matplotlib.pyplot as plt
        def finish(fig,name):
            try:
                if out is not None:
                    path = out/f'{name}.png'
                    fig.savefig(path,dpi=150,bbox_inches='tight')
                    plot_paths[name]=path
                if show:
                    plt.show()
            finally:
                plt.close(fig)
        if plots:
            for name, entry in curves.items():
                fig,ax=plt.subplots(figsize=(7,4.5))
                c=entry['posterior']; raw=entry['benchmark']
                ax.plot(c.x,c['mean'],label='Posterior mean')
                ax.fill_between(c.x,c.lower,c.upper,alpha=.22,label=f'{level:.0%} pointwise credible interval')
                if raw is not None:
                    ax.plot(raw.x,raw['true'],color='tab:orange',linewidth=1.2,alpha=.85,label='Simulated effect',zorder=3)
                    if len(raw) <= 1000:
                        ax.scatter(raw.x,raw['true'],color='tab:orange',s=9,alpha=.55,zorder=3)
                ax.set(xlabel=name,ylabel='Effect',title=f"{entry['kind'].capitalize()} effect: {name}")
                ax.legend(); fig.tight_layout(); finish(fig,f'effect_{_safe(name)}')
            fig,ax=plt.subplots(figsize=(5.5,5))
            ax.scatter(obs.y,obs.eta_mean,s=10,alpha=.6)
            lim=[min(obs.y.min(),obs.eta_mean.min()),max(obs.y.max(),obs.eta_mean.max())]
            ax.plot(lim,lim,'--',color='0.4'); ax.set(xlabel='Observed Y',ylabel='Posterior mean of signal',title='Observed versus fitted')
            finish(fig,'observed_vs_fitted')
            if signal_truth is not None:
                fig,ax=plt.subplots(figsize=(5.5,5))
                ax.scatter(signal_truth,obs.eta_mean,s=10,alpha=.6)
                v=signal_truth[np.isfinite(signal_truth)]
                if len(v):
                    lim=[min(v.min(),obs.eta_mean.min()),max(v.max(),obs.eta_mean.max())]
                    ax.plot(lim,lim,'--',color='0.4')
                ax.set(xlabel='Simulated signal',ylabel='Posterior mean of signal',title='Signal recovery')
                finish(fig,'signal_recovery')
            if model.spatial.shape is not None:
                cols=['gamma_mean','gamma_sd']
                if region_truth is not None: cols+=['gamma_true']
                lims=regions[['gamma_mean']+(['gamma_true'] if region_truth is not None else [])].to_numpy()
                lim=max(float(np.nanmax(np.abs(lims))),np.finfo(float).eps)
                for col in cols:
                    fig,ax=plt.subplots(figsize=(6,4.5))
                    a=regions[col].to_numpy().reshape(model.spatial.shape,order='F')
                    kw={} if col=='gamma_sd' else dict(cmap='coolwarm',vmin=-lim,vmax=lim)
                    im=ax.imshow(a,origin='upper',aspect='equal',**kw); fig.colorbar(im,ax=ax)
                    ax.set(title=col.replace('_',' '),xlabel='Column',ylabel='Row')
                    finish(fig,col)
        if diagnostics:
            fig,ax=plt.subplots(figsize=(6,4))
            ax.scatter(obs.eta_mean,obs.residual,s=10,alpha=.6); ax.axhline(0,color='0.4',linestyle='--')
            ax.set(xlabel='Fitted signal',ylabel='Y - fitted signal',title='Residuals versus fitted')
            finish(fig,'residuals_vs_fitted')
            from scipy.stats import probplot
            fig,ax=plt.subplots(figsize=(5,5)); probplot(obs.residual,dist='norm',plot=ax)
            ax.set_title('Residual normal Q-Q (descriptive)'); finish(fig,'residual_qq')
            # Dynesty diagnostics retain the actual nested-sampling weights.
            try:
                from dynesty import plotting as dyplot
                for name,func,kw in [('run_plot',dyplot.runplot,{}),
                    ('trace_plot',dyplot.traceplot,{'labels':list(model.theta_names),'show_titles':True}),
                    ('corner_plot',dyplot.cornerplot,{'labels':list(model.theta_names),'show_titles':True})]:
                    try:
                        fig,_=func(results,**kw); finish(fig,name)
                    except Exception as exc:
                        plot_errors.append(f'{name}: {exc}')
            except ImportError as exc:
                plot_errors.append(f'Dynesty plots unavailable: {exc}')
            if plot_errors:
                warnings.warn('; '.join(plot_errors),RuntimeWarning)
    if verbose:
        print('\nFit quality (coverage is a fraction):')
        print(fit_metrics.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    return dict(evidence=evidence,tables=tables,curves=curves,plots=plot_paths,
                plot_errors=plot_errors,output_dir=out,settings=dict(n_draws=n_draws,seed=seed,
                    level=level,center=center,disk_backed=disk,draw_storage_bytes=draw_bytes,
                    batch_size=block))
