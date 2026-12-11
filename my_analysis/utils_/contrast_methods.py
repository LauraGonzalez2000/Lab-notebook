# %% [markdown]
# CONTRAST SENSITIVITY
#
# For each ROI:
#   - response of each trial: mean(post window) - mean(pre window), same windows as the shared
#     responsiveness test (Responsiveness_methods)
#   - contrast-response function (CRF): mean response at each contrast (the other varied
#     parameter, orientation or image, pooled or separately)
#   - positive / negative / NS:
#       per contrast  -> fraction of responsive ROIs vs contrast
#       pooled        -> ONE test on all the trials (all contrasts): used to select ROIs without
#                        testing 16 conditions (a non-responsive ROI passes "any of 16" with p~56%)
#   - selected ROIs, cross-validated: ROIs selected on half of the trials, CRF measured on the
#     other half (and vice versa). Selecting and measuring on the same trials inflates the
#     response at the selection contrast (e.g. "positive at the lowest contrast").
#   - gain: slope of the linear fit of the CRF (per session), Naka-Rushton fit of the mean CRF
#
# !! The 8-contrast protocols present the contrasts in a FIXED ascending order (0.05, 0.19 ... 1,
#    then 0.05 again, 4 s inter-stimulus): the baseline of each trial still contains the decay of
#    the previous trial, the 0.05 trial always comes after the 1.0 trial (SST: ~85% of the ROIs
#    "negative" at 0.05, also with deconvolved traces). skip=[0.05]: shown (open symbols) but
#    left out of the gains / fits / slopes. Deconvolved traces (quantity='Deconvolved',
#    timecourse_methods.build_deconvolved) remove the calcium tail, not a slow decay of the activity.
#
# Statistics: one value per session (Mann-Whitney between datasets, Wilcoxon paired).

# %% PACKAGES
import os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

sys.path += [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'physion', 'src')]
sys.path += [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')]
import utils_.Responsiveness_methods as RM
from utils_.Responsiveness_methods import p_text
from utils_.tuning_methods import trial_responses, CLASS_COLORS

ALPHA = RM.ALPHA
CLASSES = ['positive', 'negative', 'NS']


#################################################################################
# 1. COMPUTATION
#################################################################################

def _other_keys(ep):
    """ varied parameters other than contrast and repeat (e.g. angle, Image-ID) """
    return [k for k in ep.varied_parameters if k not in ('repeat', 'contrast')]


def _fmt(v):
    return ('%g' % v) if isinstance(v, (float, np.floating, int, np.integer)) else str(v)


def _category(significant, value):
    pos, neg, _ = RM.classify(significant, value)
    cat = np.full(np.shape(significant), 'NS', dtype=object)
    cat[pos], cat[neg] = 'positive', 'negative'
    return cat


def _halves(cond_ids):
    """ two halves of the trials, alternating within each condition (cond_ids: int per trial) """
    A = np.zeros(len(cond_ids), dtype=bool)
    for c in np.unique(cond_ids):
        idx = np.flatnonzero(cond_ids == c)
        A[idx[::2]] = True
    return A, ~A


def _test(diff):
    """ paired t-test post vs pre (= one-sample test of post-pre) for all the ROIs -> category """
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        p = stats.ttest_1samp(diff, 0, axis=0).pvalue
    return _category(np.nan_to_num(p, nan=1.) < ALPHA, diff.mean(axis=0))


def _crf(resp, contrast, contrasts):
    """ mean response at each contrast: (n_contrasts x ROIs) """
    return np.array([resp[np.isclose(contrast, c)].mean(axis=0) for c in contrasts])


def session_contrast(data, protocol, quantity='dFoF', state='all'):
    """
    contrast responses of all the ROIs of one session

    state: 'all', 'ACT' (running during the stimulus) or 'REST'

    returns a dict:
        'filename', 'subject', 'nROIs', 'contrasts'
        'crf'        : (n_contrasts x ROIs) mean response, others pooled
        'sem'        : (n_contrasts x ROIs)
        'crf_by'     : {'angle=0': (n_contrasts x ROIs), ...} per value of the other parameter
        'category'   : (n_contrasts x ROIs) positive / negative / NS, per contrast
        'pooled'     : (ROIs,) one test on all the trials
        'halves'     : the same computed on the two halves of the trials (cross-validation):
                       dict(A=..., B=...) each with 'crf', 'category', 'pooled'
    """
    quantities = [quantity] + (['running'] if state != 'all' else [])
    ep = RM.load_episodes(data, protocol, quantities=quantities)
    cond = RM.behavioral_states(ep, state != 'all')[state]
    cond = np.ones(len(ep.contrast), dtype=bool) if cond is None else np.asarray(cond, dtype=bool)

    contrasts = np.asarray(ep.varied_parameters['contrast'], dtype=float)
    others = _other_keys(ep)
    contrast = np.asarray(ep.contrast, dtype=float)[cond]
    resp = trial_responses(ep, quantity)[cond]                      # trials x ROIs

    # shared test: per contrast (others pooled), and once with all the trials
    per_c = RM.roi_responsiveness(ep, episode_cond=cond, repetition_keys=['repeat'] + others,
                                  quantity=quantity)
    category = np.full((len(contrasts), resp.shape[1]), 'NS', dtype=object)
    for j, condition in enumerate(per_c['conditions']):
        i = np.flatnonzero(np.isclose(contrasts, condition['contrast']))[0]
        category[i] = _category(per_c['significant'][:, j], per_c['value'][:, j])
    pooled = RM.roi_responsiveness(ep, episode_cond=cond,
                                   repetition_keys=list(ep.varied_parameters.keys()),
                                   quantity=quantity)
    pooled = _category(pooled['significant'][:, 0], pooled['value'][:, 0])

    # per value of the other parameter (orientation, image)
    crf_by = {}
    if len(others) == 1:
        values = np.asarray(getattr(ep, others[0]))[cond]
        for v in ep.varied_parameters[others[0]]:
            m = values == v
            crf_by[f'{others[0]}={_fmt(v)}'] = _crf(resp[m], contrast[m], contrasts)

    # two halves of the trials, alternating within each stimulus condition
    keys = ['contrast'] + others
    stim = np.array([tuple(np.asarray(getattr(ep, k))[cond][i] for k in keys)
                     for i in range(len(contrast))], dtype=object)
    _, cond_ids = np.unique([str(s) for s in stim], return_inverse=True)
    halves = {}
    for name, h in zip(['A', 'B'], _halves(cond_ids)):
        halves[name] = dict(crf=_crf(resp[h], contrast[h], contrasts),
                            category=np.array([_test(resp[h & np.isclose(contrast, c)])
                                               for c in contrasts]),
                            pooled=_test(resp[h]))

    sem = np.array([stats.sem(resp[np.isclose(contrast, c)], axis=0) for c in contrasts])
    return dict(filename=os.path.basename(data.filename),
                subject=data.metadata.get('subject_ID', ''),
                nROIs=resp.shape[1], contrasts=contrasts, others=others, state=state,
                crf=_crf(resp, contrast, contrasts), sem=sem, crf_by=crf_by,
                category=category, pooled=pooled, halves=halves)


def with_protocol(data_s, protocol):
    """ the sessions that contain the protocol (whatever its name in the file) """
    keep = []
    for data in data_s:
        try:
            RM.protocol_name(data, protocol)
            keep.append(data)
        except ValueError:
            print(f'{os.path.basename(data.filename)}: no "{protocol}", left out')
    return keep


def dataset_contrast(data_s, protocol, verbose=True, **kwargs):
    """ session_contrast of every session (filter them first with with_protocol) """
    results = []
    for i, data in enumerate(data_s):
        results.append(session_contrast(data, protocol, **kwargs))
        if verbose:
            print(f'session {i+1}/{len(data_s)}: {results[-1]["filename"]}, {results[-1]["nROIs"]} ROIs')
    return results


def _selection(category_pooled, category_c, contrasts, cls, at):
    """ boolean ROIs: class 'positive'/'negative'/'responsive', with the pooled test or at a contrast """
    cat = category_pooled if at == 'pooled' else category_c[np.argmin(np.abs(contrasts - at))]
    return (cat != 'NS') if cls == 'responsive' else (cat == cls)


def selected(S, cls, at='pooled'):
    """ ROIs of a class (all the trials) """
    return _selection(S['pooled'], S['category'], S['contrasts'], cls, at)


def class_crf(S, cls, at='pooled', cv=True):
    """
    mean CRF of the ROIs of a class in one session (n_contrasts,), NaN if no ROI
    cv: ROIs selected on one half of the trials, CRF of the other half (mean of both ways)
    """
    if not cv:
        m = selected(S, cls, at)
        return S['crf'][:, m].mean(axis=1) if m.any() else np.full(len(S['contrasts']), np.nan)
    curves = []
    for sel, meas in [('A', 'B'), ('B', 'A')]:
        h = S['halves'][sel]
        m = _selection(h['pooled'], h['category'], S['contrasts'], cls, at)
        if m.any():
            curves.append(S['halves'][meas]['crf'][:, m].mean(axis=1))
    return np.mean(curves, axis=0) if curves else np.full(len(S['contrasts']), np.nan)


def _keep(contrasts, skip=()):
    """ contrasts used for the gains / fits (not in skip) """
    return ~np.any([np.isclose(contrasts, s) for s in skip], axis=0) if len(skip) else np.ones(len(contrasts), bool)


def gain(contrasts, crf, skip=()):
    """ slope of the linear fit of the CRF (dF/F per unit of contrast), without the skipped contrasts """
    k = _keep(contrasts, skip)
    if np.any(np.isnan(crf[k])):
        return np.nan
    return np.polyfit(contrasts[k], crf[k], 1)[0]


def naka_rushton(c, rmax, c50, n):
    return rmax * c**n / (c**n + c50**n)


def fit_naka_rushton(contrasts, crf, skip=()):
    """ -> dict(rmax, c50, n), NaN if the fit fails (negative CRFs: fitted on -crf, rmax < 0) """
    k = _keep(contrasts, skip)
    contrasts = np.asarray(contrasts)[k]
    sign = 1. if np.nansum(crf[k]) >= 0 else -1.
    y = sign*np.asarray(crf, dtype=float)[k]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            (rmax, c50, n), _ = curve_fit(naka_rushton, contrasts, y,
                                          p0=[max(np.nanmax(y), 1e-3), 0.4, 2.],
                                          bounds=([0, 0.01, 0.3], [10*max(np.nanmax(np.abs(y)), 1e-3), 2., 8.]),
                                          maxfev=10000)
        return dict(rmax=sign*rmax, c50=c50, n=n)
    except Exception:
        return dict(rmax=np.nan, c50=np.nan, n=np.nan)


def summary_table(results, skip=()):
    """
    one row per session: fractions (pooled test), gain of the cross-validated CRF of the
    positive / negative ROIs, slope of the fraction of responsive ROIs vs contrast
    results: {dataset: list of session_contrast outputs}
    """
    rows = []
    for name, sessions in results.items():
        for S in sessions:
            c = S['contrasts']
            row = dict(dataset=name, session=S['filename'], subject=S['subject'], nROIs=S['nROIs'])
            for k in ['positive', 'negative']:
                m = selected(S, k)
                row[f'n_{k}'] = int(m.sum())
                row[f'frac_{k}'] = m.mean()
                row[f'gain_{k}'] = gain(c, class_crf(S, k), skip)
                row[f'frac_slope_{k}'] = gain(c, (S['category'] == k).mean(axis=1), skip)
            row['gain_all'] = gain(c, S['crf'].mean(axis=1), skip)
            rows.append(row)
    return pd.DataFrame(rows)


def compare_datasets(summary, column):
    """ Mann-Whitney between the datasets (one value per session), for 2 datasets """
    groups = [df[column].dropna().values for _, df in summary.groupby('dataset', sort=False)]
    names = list(summary['dataset'].unique())
    if len(groups) != 2 or min(len(g) for g in groups) < 2:
        return dict(names=names, n=[len(g) for g in groups], p=np.nan)
    return dict(names=names, n=[len(g) for g in groups],
                p=stats.mannwhitneyu(groups[0], groups[1]).pvalue)


#################################################################################
# 2. PLOTS
#################################################################################

def _clean(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)


def _errorbar(ax, c, mean, sem, color, skip=(), label=None, ls='-'):
    """ mean +- sem, skipped contrasts as open symbols (not joined) """
    k = _keep(c, skip)
    ax.errorbar(c[k], mean[k], yerr=np.broadcast_to(sem, mean.shape)[k], color=color, marker='o',
                ms=3, lw=1.5, ls=ls, label=label)
    if (~k).any():
        ax.errorbar(c[~k], mean[~k], yerr=np.broadcast_to(sem, mean.shape)[~k], color=color,
                    marker='o', ms=3, mfc='white', ls='none', lw=1)


def _mean_sem(curves):
    curves = np.array([c for c in curves if not np.all(np.isnan(c))])
    if len(curves) == 0:
        return None, None, 0
    sem = curves.std(axis=0)/np.sqrt(len(curves)) if len(curves) > 1 else 0*curves[0]
    return curves.mean(axis=0), sem, len(curves)


def plot_fraction_vs_contrast(results, colors, skip=()):
    """ % of positive / negative ROIs at each contrast (shared test), mean +- sem over sessions """
    fig, AX = plt.subplots(1, 2, figsize=(5, 2.4), sharey=True)
    summary = summary_table(results, skip) if len(results) == 2 else None
    for ax, k in zip(AX, ['positive', 'negative']):
        for name, sessions in results.items():
            c = sessions[0]['contrasts']
            mean, sem, n = _mean_sem([100*(S['category'] == k).mean(axis=1) for S in sessions])
            _errorbar(ax, c, mean, sem, colors[name], skip, label=f'{name} (n={n})')
        title = f'{k} ROIs'
        if summary is not None:
            title += f'\nslope: {p_text(compare_datasets(summary, f"frac_slope_{k}")["p"])}'
        ax.set_title(title, fontsize=8)
        ax.set_xlabel('contrast')
        _clean(ax)
    AX[0].set_ylabel('% of ROIs (per contrast)')
    AX[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    return fig, AX


def plot_crf(results, colors, at='pooled', classes=('positive', 'negative'), show_same=False,
             fit=True, skip=()):
    """
    CRF of the ROIs of each class, cross-validated, mean +- sem over sessions
    at: 'pooled' (selected with all the contrasts) or a contrast (e.g. 0.05: positive at the
        lowest contrast); show_same: also the CRF with the same trials for selection (dashed)
    fit: Naka-Rushton fit of the mean CRF (thin line)
    """
    fig, AX = plt.subplots(1, len(classes), figsize=(2.6*len(classes), 2.4), squeeze=False)
    for ax, k in zip(AX[0], classes):
        for name, sessions in results.items():
            c = sessions[0]['contrasts']
            mean, sem, n = _mean_sem([class_crf(S, k, at, cv=True) for S in sessions])
            if mean is None:
                continue
            n_rois = sum(selected(S, k, at).sum() for S in sessions)
            label = f'{name} ({n_rois} ROIs, {n} sessions)'
            p = fit_naka_rushton(c, mean, skip) if fit else None
            if fit and not np.isnan(p['c50']):
                kept = c[_keep(c, skip)]
                if p['c50'] < kept.min():
                    label += f', c50<{kept.min():.2f}'
                elif p['c50'] > kept.max():
                    label += ', not saturating'
                else:
                    label += f", c50={p['c50']:.2f}"
                x = np.linspace(kept.min(), c.max(), 100)
                ax.plot(x, naka_rushton(x, abs(p['rmax']), p['c50'], p['n'])*np.sign(p['rmax']),
                        color=colors[name], lw=1)
            _errorbar(ax, c, mean, sem, colors[name], skip, ls='none' if fit else '-', label=label)
            if show_same:
                same, _, _ = _mean_sem([class_crf(S, k, at, cv=False) for S in sessions])
                ax.plot(c, same, color=colors[name], ls='--', lw=1, label=f'{name}, same trials')
        ax.axhline(0, color='k', lw=0.4, ls=':')
        where = 'all contrasts' if at == 'pooled' else f'contrast {at:g}'
        ax.set_title(f'{k} ROIs\nselected on {where}', fontsize=8)
        ax.set_xlabel('contrast')
        _clean(ax)
    AX[0, 0].set_ylabel('post-pre dF/F\n(cross-validated)')
    for ax in AX[0]:
        ax.legend(fontsize=5.5, frameon=False)
    fig.tight_layout()
    return fig, AX


def plot_session_metric(summary, column, colors, ylabel=None, ax=None):
    """ one dot per session, per dataset (+ Mann-Whitney if 2 datasets) """
    if ax is None:
        fig, ax = plt.subplots(figsize=(1.2+0.6*summary['dataset'].nunique(), 2.4))
    else:
        fig = ax.figure
    names = list(summary['dataset'].unique())
    rng = np.random.default_rng(0)
    for i, name in enumerate(names):
        y = summary.loc[summary['dataset'] == name, column].dropna().values
        ax.scatter(i + 0.08*rng.standard_normal(len(y)), y, s=10, color=colors[name], alpha=0.7)
        if len(y):
            ax.errorbar(i + 0.3, y.mean(), yerr=stats.sem(y) if len(y) > 1 else 0,
                        color='k', marker='_', ms=10, capsize=0)
    ax.axhline(0, color='k', lw=0.4, ls=':')
    ax.set_xticks(range(len(names)), names, rotation=30, ha='right', fontsize=7)
    ax.set_xlim(-0.5, len(names) - 0.3)
    ax.set_ylabel(ylabel or column)
    if len(names) == 2:
        ax.set_title(p_text(compare_datasets(summary, column)['p']), fontsize=8)
    _clean(ax)
    fig.tight_layout()
    return fig, ax


def plot_gains(summary, colors):
    """ gain of the CRF of positive / negative ROIs, and of all the ROIs, per session """
    cols = [('gain_positive', 'gain, positive ROIs'), ('gain_negative', 'gain, negative ROIs'),
            ('gain_all', 'gain, all ROIs')]
    fig, AX = plt.subplots(1, 3, figsize=(1.8*3 + 0.4*summary['dataset'].nunique(), 2.6))
    for ax, (col, label) in zip(AX, cols):
        plot_session_metric(summary, col, colors, ylabel=label + '\n(dF/F per contrast unit)', ax=ax)
    fig.tight_layout()
    return fig, AX


def plot_by_other(sessions, color_list=('k', 'tab:grey'), classes=('positive', 'negative'), skip=()):
    """
    CRF for each value of the other parameter (orientation / image), ROIs selected with the
    pooled test, mean +- sem over sessions; p: Wilcoxon paired on the per-session gains
    """
    labels = list(sessions[0]['crf_by'].keys())
    c = sessions[0]['contrasts']
    fig, AX = plt.subplots(1, len(classes), figsize=(2.6*len(classes), 2.4), squeeze=False)
    for ax, k in zip(AX[0], classes):
        gains = {}
        for label, color in zip(labels, color_list):
            curves = []
            for S in sessions:
                m = selected(S, k)
                curves.append(S['crf_by'][label][:, m].mean(axis=1) if m.any() else np.full(len(c), np.nan))
            gains[label] = np.array([gain(c, cu, skip) for cu in curves])
            mean, sem, n = _mean_sem(curves)
            if mean is not None:
                _errorbar(ax, c, mean, sem, color, skip, label=label)
        title = f'{k} ROIs'
        if len(labels) == 2:
            a, b = gains[labels[0]], gains[labels[1]]
            ok = ~np.isnan(a) & ~np.isnan(b)
            if ok.sum() > 1:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    title += f'\ngain: {p_text(stats.wilcoxon(a[ok], b[ok]).pvalue)} (n={ok.sum()})'
        ax.set_title(title, fontsize=8)
        ax.axhline(0, color='k', lw=0.4, ls=':')
        ax.set_xlabel('contrast')
        _clean(ax)
    AX[0, 0].set_ylabel('post-pre dF/F')
    AX[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    return fig, AX


def subsets(sessions, cls):
    """ ROI indices per session for generate_figures_GROUP(subset_rois=...): pooled test """
    if cls == 'all':
        return None
    return [list(np.flatnonzero(selected(S, cls))) for S in sessions]
