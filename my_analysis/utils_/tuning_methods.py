# %% [markdown]
# ORIENTATION TUNING
#
# For each ROI and each contrast:
#   - responsiveness: the same test as in the other analyses (Responsiveness_methods),
#     all the orientations pooled -> positive / negative / NS
#   - response of each trial: mean(post window) - mean(pre window), same windows as the test
#   - orientation selectivity index (vector OSI):
#         OSI = | sum_theta R(theta) exp(2i theta) | / sum_theta |R(theta)|
#     = 1 - circular variance when all the responses are positive, and still defined
#     (between 0 and 1, no clipping) when some or all the responses are negative
#   - preferred orientation: angle of the vector, for negative ROIs the orientation of
#     the strongest suppression (sign = sign of the mean response over all the trials)
#   - "tuned": OSI larger than with the orientation labels shuffled across trials
#     (the OSI of pure noise is > 0, the shuffle gives what to expect without tuning)
#   - aligned tuning curves, cross-validated: preferred orientation chosen on half of the
#     trials, curve measured on the other half (and vice versa). With the same trials for
#     both, untuned ROIs show a peak at 0 deg anyway.
#
# Statistics: one value per session (fractions, medians), never the ROIs pooled.

# %% PACKAGES
import os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

sys.path += [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'physion', 'src')]
sys.path += [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')]
import utils_.Responsiveness_methods as RM
from utils_.Responsiveness_methods import p_text

# %% SETTINGS
N_SHUFFLES = 1000
ALPHA = RM.ALPHA
CLASSES = ['positive', 'negative', 'NS']
CLASS_COLORS = {'positive': RM.COLORS[0], 'negative': RM.COLORS[1], 'NS': RM.COLORS[2]}
CONTRAST_COLORS = {1.0: 'black', 0.5: 'slategrey'}


def contrast_color(c):
    return CONTRAST_COLORS.get(float(c), 'tab:grey')


#################################################################################
# 1. COMPUTATION
#################################################################################

def trial_responses(ep, quantity='dFoF', t_window=RM.T_WINDOW):
    """ post - pre of every episode and ROI (episodes x ROIs), windows of the shared test """
    props = RM.stat_test_props(ep, t_window)
    resp = np.asarray(getattr(ep, quantity))
    pre = resp[:, :, ep.compute_interval_cond(props['interval_pre'])].mean(axis=-1)
    post = resp[:, :, ep.compute_interval_cond(props['interval_post'])].mean(axis=-1)
    return post - pre


def orientation_means(resp, labels, n_ori):
    """ resp (trials x ROIs), labels (trials,) or (shuffles x trials) -> (.. x n_ori x ROIs) """
    labels = np.asarray(labels)
    onehot = (labels[..., None, :] == np.arange(n_ori)[:, None]).astype(float)
    counts = onehot.sum(axis=-1, keepdims=True)
    return (onehot @ resp) / counts


def vector_osi(R, angles):
    """ R (.. x n_ori x ROIs) mean responses -> OSI (.. x ROIs), vector (complex) """
    z = np.exp(2j*np.deg2rad(angles))[:, None]
    vector = (R*z).sum(axis=-2)
    norm = np.abs(R).sum(axis=-2)
    with np.errstate(invalid='ignore', divide='ignore'):
        osi = np.where(norm > 0, np.abs(vector)/norm, np.nan)
    return osi, vector


def aligned_offsets(n_ori):
    """ offsets (in orientation steps) of the aligned curves: -3..4 for 8 orientations """
    return np.arange(-(n_ori//2-1), n_ori//2+1)


def align(R, pref_index):
    """ R (n_ori x ROIs) -> (n_offsets x ROIs), preferred orientation at offset 0 """
    n_ori = R.shape[0]
    rows = (pref_index[None, :] + aligned_offsets(n_ori)[:, None]) % n_ori
    return np.take_along_axis(R, rows, axis=0)


def _halves(labels, n_ori):
    """ two halves of the trials, alternating within each orientation """
    A, B = [], []
    for o in range(n_ori):
        idx = np.flatnonzero(labels == o)
        A.append(idx[::2]); B.append(idx[1::2])
    return np.concatenate(A), np.concatenate(B)


def _contrast_tuning(resp, labels, angles, n_shuffles, rng):
    """ tuning of all the ROIs from the trials of one contrast """
    n_ori = len(angles)
    R = orientation_means(resp, labels, n_ori)                         # n_ori x ROIs
    sem = np.array([stats.sem(resp[labels == o], axis=0) for o in range(n_ori)])
    sign = np.sign(resp.mean(axis=0))                                  # unchanged by shuffling
    sign[sign == 0] = 1
    osi, vector = vector_osi(R, angles)
    pref = (np.rad2deg(np.angle(sign*vector))/2.) % 180.

    # null: orientation labels shuffled across the trials
    shuffled = np.array([rng.permutation(labels) for _ in range(n_shuffles)])
    null, _ = vector_osi(orientation_means(resp, shuffled, n_ori), angles)  # shuffles x ROIs
    with np.errstate(invalid='ignore'):
        p = (1 + np.sum(null >= osi[None, :], axis=0)) / (1 + n_shuffles)
    p[np.isnan(osi)] = 1.

    # aligned curves (signed responses -> the preferred orientation is the strongest response
    #   for positive ROIs, the strongest suppression for negative ROIs)
    same = align(R, np.argmax(sign*R, axis=0))
    A, B = _halves(labels, n_ori)
    RA = orientation_means(resp[A], labels[A], n_ori)
    RB = orientation_means(resp[B], labels[B], n_ori)
    cv = (align(RB, np.argmax(sign*RA, axis=0)) + align(RA, np.argmax(sign*RB, axis=0)))/2.

    return dict(mean=R, sem=sem, sign=sign, osi=osi, pref=pref,
                null=null, null_mean=np.nanmean(null, axis=0), p=p, tuned=p < ALPHA,
                same=same, cv=cv, n_trials=np.bincount(labels, minlength=n_ori))


def session_tuning(data, protocol,
                   quantity='dFoF',
                   state='all',
                   n_shuffles=N_SHUFFLES,
                   seed=0):
    """
    tuning of all the ROIs of one session, for each contrast

    state: 'all', 'ACT' (running during the stimulus) or 'REST'

    returns a dict:
        'filename', 'subject', 'angles', 'contrasts', 'nROIs', 'offsets' (aligned curves, deg)
        'per_contrast': {contrast: dict(
            category (ROIs,) 'positive'/'negative'/'NS', mean / sem (n_ori x ROIs),
            osi, pref (deg), sign, p, tuned, null (shuffles x ROIs), null_mean,
            same / cv (n_offsets x ROIs): aligned curves, same trials / cross-validated)}
    """
    rng = np.random.default_rng(seed)
    quantities = [quantity] + (['running'] if state != 'all' else [])
    ep = RM.load_episodes(data, protocol, quantities=quantities)
    episode_cond = RM.behavioral_states(ep, state != 'all')[state]
    episode_cond = np.ones(len(ep.angle), dtype=bool) if episode_cond is None else episode_cond

    angles = np.asarray(ep.varied_parameters['angle'], dtype=float)
    contrasts = np.asarray(ep.varied_parameters.get('contrast', [np.nan]), dtype=float)
    labels_all = np.searchsorted(angles, np.asarray(ep.angle, dtype=float))
    resp_all = trial_responses(ep, quantity)

    # shared responsiveness test, all orientations pooled, one condition per contrast
    test = RM.roi_responsiveness(ep, episode_cond=episode_cond,
                                 repetition_keys=['repeat', 'angle'], quantity=quantity)

    per_contrast = {}
    for c in contrasts:
        cond = episode_cond.copy()
        if not np.isnan(c):
            cond &= np.isclose(np.asarray(ep.contrast, dtype=float), c)
        res = _contrast_tuning(resp_all[cond], labels_all[cond], angles, n_shuffles, rng)
        category = np.full(resp_all.shape[1], 'NS', dtype=object)
        for j, condition in enumerate(test['conditions']):
            if np.isnan(c) or np.isclose(condition.get('contrast', c), c):
                pos, neg, _ = RM.classify(test['significant'][:, j], test['value'][:, j])
                category[pos], category[neg] = 'positive', 'negative'
        res['category'] = category
        per_contrast[float(c)] = res

    return dict(filename=os.path.basename(data.filename),
                subject=data.metadata.get('subject_ID', ''),
                angles=angles, contrasts=[float(c) for c in contrasts],
                nROIs=resp_all.shape[1], state=state,
                offsets=aligned_offsets(len(angles))*np.diff(angles)[0],
                per_contrast=per_contrast)


def dataset_tuning(data_s, protocol, verbose=True, **kwargs):
    """ session_tuning of every session (same arguments) """
    tunings = []
    for i, data in enumerate(data_s):
        tunings.append(session_tuning(data, protocol, **kwargs))
        if verbose:
            print(f'session {i+1}/{len(data_s)}: {tunings[-1]["filename"]}, {tunings[-1]["nROIs"]} ROIs')
    return tunings


def summary_table(tunings):
    """ one row per session and contrast: fractions and median OSI (statistics unit = session) """
    rows = []
    for T in tunings:
        for c, res in T['per_contrast'].items():
            cat, tuned = res['category'], res['tuned']
            row = dict(session=T['filename'], subject=T['subject'], contrast=c, nROIs=T['nROIs'])
            for k in CLASSES:
                m = cat == k
                row[f'n_{k}'] = int(m.sum())
                row[f'frac_{k}'] = m.mean()
                row[f'frac_tuned_{k}'] = tuned[m].mean() if m.any() else np.nan
                row[f'osi_{k}'] = np.nanmedian(res['osi'][m]) if m.any() else np.nan
                row[f'osi_minus_null_{k}'] = np.nanmedian((res['osi']-res['null_mean'])[m]) if m.any() else np.nan
            row['frac_tuned'] = tuned.mean()
            rows.append(row)
    return pd.DataFrame(rows)


def _wilcoxon(d):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # small samples: exact test, scipy warns anyway
        return stats.wilcoxon(d).pvalue


def vs_chance(summary, column, chance=ALPHA):
    """ per contrast: Wilcoxon test of the per-session values against the chance level """
    out = {}
    for c, df in summary.groupby('contrast'):
        x = df[column].dropna().values
        p = _wilcoxon(x - chance) if (len(x) > 1 and np.any(x != chance)) else np.nan
        out[c] = dict(n=len(x), mean=np.mean(x) if len(x) else np.nan, p=p)
    return out


def compare_contrasts(summary, column):
    """ paired Wilcoxon test between the two contrasts (sessions with both values) """
    wide = summary.pivot(index='session', columns='contrast', values=column).dropna()
    if wide.shape[1] != 2 or len(wide) < 2:
        return dict(n=len(wide), p=np.nan)
    a, b = wide.iloc[:, 0].values, wide.iloc[:, 1].values
    p = _wilcoxon(a - b) if np.any(a != b) else 1.
    return dict(n=len(wide), p=p, contrasts=list(wide.columns))


#################################################################################
# 2. PLOTS
#################################################################################

def plot_roi_grid(T, ncols=6, contrasts=None):
    """ tuning curve (mean +- sem over trials) of every ROI of one session """
    contrasts = T['contrasts'] if contrasts is None else contrasts
    n = T['nROIs']
    nrows = int(np.ceil(n/ncols))
    fig, AX = plt.subplots(nrows, ncols, figsize=(1.7*ncols, 1.5*nrows), squeeze=False,
                           sharex=True)
    for i, ax in enumerate(AX.flat):
        if i >= n:
            ax.axis('off')
            continue
        lines = []
        for c in contrasts:
            res = T['per_contrast'][c]
            ax.errorbar(T['angles'], res['mean'][:, i], yerr=res['sem'][:, i],
                        color=contrast_color(c), lw=1, ms=2, marker='o', capsize=0)
            lines.append('c=%g: %s, OSI %.2f%s' % (c, res['category'][i][:3],
                                                    res['osi'][i], '*' if res['tuned'][i] else ''))
        ax.axhline(0, color='k', lw=0.4, ls=':')
        ax.set_title('\n'.join([f'ROI {i}'] + lines), fontsize=5, pad=2)
        ax.tick_params(labelsize=6)
        ax.set_xticks([0, 90])
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
    for ax in AX[-1]:
        ax.set_xlabel('angle (deg)', fontsize=7)
    for ax in AX[:, 0]:
        ax.set_ylabel('post-pre dF/F', fontsize=7)
    fig.suptitle(f"{T['filename']}:  " +
                 ', '.join(f'c={c:g} ({contrast_color(c)})' for c in contrasts) +
                 f";  * tuned (shuffle p<{ALPHA});  pos/neg/NS: shared test", fontsize=8)
    fig.tight_layout()
    return fig, AX


def plot_responsiveness(summary):
    """ fraction of positive / negative ROIs per contrast, one line per session """
    contrasts = sorted(summary['contrast'].unique())
    fig, AX = plt.subplots(1, 2, figsize=(4, 2.2), sharey=True)
    for ax, k in zip(AX, ['positive', 'negative']):
        wide = summary.pivot(index='session', columns='contrast', values=f'frac_{k}')[contrasts]
        x = np.arange(len(contrasts))
        for _, row in wide.iterrows():
            ax.plot(x, 100*row.values, color='lightgrey', lw=0.8, marker='o', ms=2.5)
        m, s = 100*wide.mean(), 100*wide.sem()
        ax.errorbar(x, m.values, yerr=s.values, color=CLASS_COLORS[k], lw=2, marker='o', ms=4)
        test = compare_contrasts(summary, f'frac_{k}')
        ax.set_title(f'{k}\n{p_text(test["p"])} (n={test["n"]} sessions)', fontsize=8)
        ax.set_xticks(x, [f'c={c:g}' for c in contrasts])
        ax.set_xlim(-0.4, len(contrasts)-0.6)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
    AX[0].set_ylabel('% of ROIs')
    fig.tight_layout()
    return fig, AX


def plot_fraction_tuned(summary, classes=('positive', 'negative', 'NS')):
    """ fraction of tuned ROIs per session, per contrast and class, vs chance (5%) """
    contrasts = sorted(summary['contrast'].unique())
    fig, AX = plt.subplots(1, len(classes), figsize=(2*len(classes), 2.3), sharey=True,
                           squeeze=False)
    for ax, k in zip(AX[0], classes):
        col = f'frac_tuned_{k}'
        wide = summary.pivot(index='session', columns='contrast', values=col)[contrasts]
        x = np.arange(len(contrasts))
        for _, row in wide.iterrows():
            ax.plot(x, 100*row.values, color='lightgrey', lw=0.8, marker='o', ms=2.5)
        ax.errorbar(x, 100*wide.mean().values, yerr=100*wide.sem().values,
                    color=CLASS_COLORS[k], lw=2, marker='o', ms=4)
        ax.axhline(100*ALPHA, color='k', ls='--', lw=0.8)
        chance = vs_chance(summary, col)
        for xi, c in zip(x, contrasts):
            ax.annotate(p_text(chance[c]['p']), (xi, 1.0), xycoords=('data', 'axes fraction'),
                        ha='center', va='bottom', fontsize=6)
        ax.set_title(f'{k} ROIs\n', fontsize=8)
        ax.set_xticks(x, [f'c={c:g}' for c in contrasts])
        ax.set_xlim(-0.4, len(contrasts)-0.6)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
    AX[0, 0].set_ylabel('% tuned (shuffle test)')
    AX[0, 0].annotate('chance', (0.98, 100*ALPHA), xycoords=('axes fraction', 'data'),
                      ha='right', va='bottom', fontsize=6)
    fig.suptitle('one line per session; p: Wilcoxon vs 5% across sessions', fontsize=7, y=0.02,
                 va='bottom')
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig, AX


def plot_osi_distributions(tunings, classes=('positive', 'negative')):
    """ OSI of the responsive ROIs vs the OSI with shuffled labels (descriptive, ROIs pooled) """
    contrasts = tunings[0]['contrasts']
    bins = np.linspace(0, 1, 21)
    fig, AX = plt.subplots(1, len(contrasts), figsize=(2.3*len(contrasts), 2.2), sharey=True,
                           squeeze=False)
    for ax, c in zip(AX[0], contrasts):
        null = np.concatenate([T['per_contrast'][c]['null'][:, np.isin(T['per_contrast'][c]['category'], classes)].ravel()
                               for T in tunings])
        ax.hist(null[~np.isnan(null)], bins=bins, density=True, histtype='stepfilled',
                color='lightgrey', label='shuffled')
        for k in classes:
            osi = np.concatenate([T['per_contrast'][c]['osi'][T['per_contrast'][c]['category'] == k]
                                  for T in tunings])
            ax.hist(osi[~np.isnan(osi)], bins=bins, density=True, histtype='step', lw=1.5,
                    color=CLASS_COLORS[k], label=f'{k} (n={np.sum(~np.isnan(osi))})')
        ax.set_title(f'contrast {c:g}', fontsize=8)
        ax.set_xlabel('OSI')
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
    AX[0, 0].set_ylabel('density')
    handles, labels = AX[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, frameon=False, loc='lower center', ncol=len(labels))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig, AX


def plot_aligned_curves(tunings, contrast, classes=('positive', 'negative')):
    """
    tuning curves aligned on the preferred orientation, mean over the ROIs of each session
    then mean +- sem over sessions; dashed: same trials (biased), solid: cross-validated
    """
    offsets = tunings[0]['offsets']
    fig, AX = plt.subplots(1, len(classes), figsize=(2.4*len(classes), 2.2), squeeze=False)
    for ax, k in zip(AX[0], classes):
        n_rois = 0
        for key, ls, label in [('same', '--', 'same trials'), ('cv', '-', 'cross-validated')]:
            per_session = []
            for T in tunings:
                res = T['per_contrast'][contrast]
                m = res['category'] == k
                if m.any():
                    per_session.append(res[key][:, m].mean(axis=1))
                    n_rois += m.sum() if key == 'cv' else 0
            if not per_session:
                continue
            per_session = np.array(per_session)
            mean = per_session.mean(axis=0)
            sem = per_session.std(axis=0)/np.sqrt(len(per_session)) if len(per_session) > 1 else 0*mean
            ax.plot(offsets, mean, ls=ls, color=CLASS_COLORS[k], lw=1.5, label=label)
            ax.fill_between(offsets, mean-sem, mean+sem, color=CLASS_COLORS[k], alpha=0.2, lw=0)
        ax.axhline(0, color='k', lw=0.4, ls=':')
        ax.set_title(f'{k} ROIs, c={contrast:g}\n{n_rois} ROIs, {len(per_session)} sessions',
                     fontsize=8)
        ax.set_xticks(offsets, ['%g' % o if o in (0, 90) else '' for o in offsets])
        ax.set_xlabel('angle from preferred (deg)')
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
    AX[0, 0].set_ylabel('post-pre dF/F')
    AX[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    return fig, AX


def plot_preferred(tunings, contrast, classes=('positive', 'negative')):
    """ preferred orientation of the tuned ROIs (count, ROIs pooled) """
    angles = tunings[0]['angles']
    step = np.diff(angles)[0]
    edges = np.append(angles - step/2, angles[-1] + step/2)
    fig, ax = plt.subplots(figsize=(2.8, 2.2))
    width = step/(len(classes)+1)
    for j, k in enumerate(classes):
        pref = np.concatenate([T['per_contrast'][contrast]['pref'][
                    (T['per_contrast'][contrast]['category'] == k) & T['per_contrast'][contrast]['tuned']]
                               for T in tunings])
        counts, _ = np.histogram((pref + step/2) % 180 - step/2, bins=edges)
        ax.bar(angles + (j - (len(classes)-1)/2)*width, counts, width=width*0.9,
               color=CLASS_COLORS[k], label=f'{k} (n={len(pref)})')
    ax.set_xticks(angles, ['%g' % a for a in angles], fontsize=6)
    ax.set_xlabel('preferred orientation (deg)')
    ax.set_ylabel('tuned ROIs')
    ax.set_title(f'c={contrast:g} (negative: strongest suppression)', fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig, ax
