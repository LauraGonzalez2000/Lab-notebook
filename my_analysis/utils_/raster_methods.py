"""
RASTERS OF THE EVOKED RESPONSES (trial-averaged dF/F of every ROI, sessions pooled)

    evoked_patterns(EP_s, ...)      -> the numbers: one ROI x time matrix per stimulus
                                       condition (and behavioral state), ROI order,
                                       trial counts, responsiveness of each ROI
    plot_evoked_pattern(EP_s, ...)  -> one raster per condition (and state)

The stimulus conditions are matched between sessions by their parameter values
    (e.g. "contrast=0.6"), not by their position in each protocol.
The ROIs are ordered once per condition, on all its trials, and keep that order in the
    ACT and REST columns; the responsiveness (positive / negative / not significant) is the
    test of Responsiveness_methods (same windows, same threshold).
"""
import os, sys
import numpy as np
import matplotlib.colors as mcolors
from matplotlib.transforms import blended_transform_factory
from scipy.cluster.hierarchy import linkage, leaves_list, optimal_leaf_ordering
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(HERE, '..', '..', 'physion', 'src'), os.path.join(HERE, '..')]
from physion.utils import plot_tools as pt

from utils_.Responsiveness_methods import T_WINDOW, COLORS, roi_responsiveness, classify,\
        condition_label, behavioral_states
from utils_.protocol_names import short_name

N_MIN_TRIALS = 3 # minimum number of trials of a session in a column (otherwise blank rows)


#################################################################################
# COLORMAPS
#################################################################################

def nonlinear_cmap(cmap, vmin, vmax, exp=0.5, N=256):
    """
    Smooth nonlinear remapping of a colormap with:
    - asymmetric vmin/vmax
    - midpoint fixed at value = 0
    - power-law control of color saturation
    """
    i = np.linspace(0, 1, N)
    mid = (0 - vmin) / (vmax - vmin)  # where value=0 lies in the data range
    i_nl = np.empty_like(i)
    left, right = i <= mid, i > mid
    i_nl[left] = 0.5 * (i[left] / mid) ** exp                      # vmin -> 0
    i_nl[right] = 0.5 + 0.5 * ((i[right] - mid) / (1 - mid)) ** exp # 0 -> vmax
    return mcolors.ListedColormap(cmap(i_nl))


def graywarm_cmap(vmin=-1, vmax=3, exp=0.7):
    """ blue (negative) - gray (zero) - red (positive), nonlinear (see nonlinear_cmap) """
    cmap = mcolors.LinearSegmentedColormap.from_list("graywarm",
                                                     ["#3b4cc0", "#bdbbbb", "#b40426"], N=256)
    return nonlinear_cmap(cmap, vmin=vmin, vmax=vmax, exp=exp, N=256)


# responsiveness strip: negative, not significant, positive (not tested: blank)
SIGN_CMAP = mcolors.ListedColormap([COLORS[1], 'white', COLORS[0]])


#################################################################################
# COMPUTATION
#################################################################################

def episode_labels(ep, quantity='dFoF'):
    """
    condition of each episode as a label of its parameter values ("contrast=0.6", ...),
        and {label: {parameter: value}}
    """
    keys = [k for k in ep.varied_parameters if k!='repeat']
    n = np.asarray(getattr(ep, quantity)).shape[0]
    conditions = [{k: getattr(ep, k)[i] for k in keys} for i in range(n)]
    labels = np.array([condition_label(c) for c in conditions])
    return labels, {l: c for l, c in zip(labels, conditions)}


def roi_order(X_all, t, duration, clustering='amplitude', t_window=T_WINDOW):
    """
    order of the rows of X_all (ROIs x time), rows without data at the end
        'amplitude' : mean response over the last t_window s of the stimulus (decreasing)
        'PCA'       : score on the first principal component (smooth gradients)
        'corr_link' : hierarchical clustering on correlations (discrete clusters)
        None        : no reordering
    """
    valid = np.isfinite(X_all).all(axis=1) & (np.nanstd(X_all, axis=1) > 0)
    valid_indices = np.where(valid)[0]
    X = X_all[valid]
    if len(X)<2:
        order_valid = np.arange(len(X))
    elif clustering=='amplitude':
        window = (t>=duration-t_window) & (t<duration)
        order_valid = np.argsort(-np.mean(X[:, window], axis=1))
    elif clustering=='PCA':
        Xz = (X - np.mean(X, axis=1, keepdims=True)) / np.std(X, axis=1, keepdims=True)
        order_valid = np.argsort(-PCA(n_components=1).fit_transform(Xz).squeeze())
    elif clustering=='corr_link':
        dist = pdist(X, metric='correlation')
        Z = linkage(dist, method="weighted")
        order_valid = leaves_list(optimal_leaf_ordering(Z, dist))
    else:
        order_valid = np.arange(len(X))
    return np.concatenate([valid_indices[order_valid], np.where(~valid)[0]]).astype(int)


def evoked_patterns(EP_s,
                    quantity='dFoF',
                    behavior_split=False,
                    clustering='amplitude',
                    n_min_trials=N_MIN_TRIALS,
                    with_responsiveness=True,
                    only_responsive=False):
    """
    trial-averaged responses of all the ROIs of all the sessions, per stimulus condition
        (and per behavioral state: ACT = running during the stimulus, REST)

    EP_s: EpisodeData of the same protocol, one per session (same pre-stimulus window,
          e.g. built with Responsiveness_methods.load_episodes; with "running" for behavior_split)
    n_min_trials: sessions with fewer trials in a column -> blank (NaN) rows
    with_responsiveness: test of each ROI per column (Responsiveness_methods)
    only_responsive: only the ROIs significantly responsive (positive or negative) to the
          condition (all its trials)

    returns a list of columns (dicts), order: condition -> state
        'label', 'condition', 'state'
        'X'        : ROIs x time (baseline-subtracted, ordered rows)
        'sign'     : responsiveness of the ordered rows: +1, -1, 0 (not significant), NaN (not tested)
        'order'    : row indices in the ROIs of all sessions (concatenated)
        'n_trials' : trials per session used in the column (0 = blank rows)
        'stim'     : (session, episode) of an episode of that condition, for the stimulus picture
    """
    ep0 = EP_s[0]
    t, duration = ep0.t, ep0.time_duration[0]
    baseline = (t>=-T_WINDOW) & (t<0)

    labels_s, conditions = [], {}
    for ep in EP_s:
        labels, conds = episode_labels(ep, quantity)
        labels_s.append(labels)
        conditions.update({l: c for l, c in conds.items() if l not in conditions})
    all_labels = sorted(conditions, key=lambda l: tuple(conditions[l].values()))

    states_s = [behavioral_states(ep, behavior_split) for ep in EP_s]
    states = list(states_s[0].keys())
    for i, st in enumerate(states_s):
        if behavior_split:
            print("session %i: %i ACT / %i REST episodes" % (i, st['ACT'].sum(), st['REST'].sum()))

    # responsiveness of each ROI, per session, state and condition: {label: (significant, value)}
    test_states = ['all'] + ([s for s in states if s!='all'])
    tests = []
    for ep, st in zip(EP_s, states_s):
        tests.append({})
        for state in test_states if (with_responsiveness or only_responsive) else []:
            r = roi_responsiveness(ep, episode_cond=st.get(state), repetition_keys=['repeat'],
                                   quantity=quantity)
            tests[-1][state] = {condition_label(c): (r['significant'][:, i], r['value'][:, i])
                                for i, c in enumerate(r['conditions'])}

    def column(label, state):
        """ rows concatenated over sessions, NaN for sessions with < n_min_trials trials """
        rows, signs, n_trials = [], [], []
        for ep, labels, st, test in zip(EP_s, labels_s, states_s, tests):
            resp = np.asarray(getattr(ep, quantity))
            cond = labels==label
            if st.get(state) is not None:
                cond = cond & st[state]
            n_trials.append(int(np.sum(cond)))
            if np.sum(cond) < n_min_trials:
                rows.append(np.full(resp.shape[1:], np.nan))
            else:
                rows.append(np.nanmean(resp[cond], axis=0))
            sign = np.full(resp.shape[1], np.nan)
            if label in test.get(state, {}):
                pos, neg, _ = classify(*test[state][label])
                sign = pos.astype(float) - neg.astype(float)
            signs.append(sign)
        X = np.concatenate(rows, axis=0)
        X = X - np.nanmean(X[:, baseline], axis=1, keepdims=True) # baseline subtraction
        return X, np.concatenate(signs), n_trials

    columns = []
    for label in all_labels:
        X_all, sign_all, _ = column(label, 'all')
        order = roi_order(X_all, t, duration, clustering=clustering)
        if only_responsive:
            order = np.array([i for i in order if sign_all[i] in [1, -1]], dtype=int)
        session = [i for i, labels in enumerate(labels_s) if label in labels][0]
        stim = (session, int(np.flatnonzero(labels_s[session]==label)[0]))
        for state in states:
            X, sign, n_trials = (X_all, sign_all, None) if state=='all' else column(label, state)
            if n_trials is None:
                n_trials = [int(np.sum(labels==label)) for labels in labels_s]
            columns.append(dict(label=label, condition=conditions[label], state=state,
                                X=X[order], sign=sign[order], order=order,
                                n_trials=n_trials, stim=stim))
    return columns


#################################################################################
# PLOT
#################################################################################

def plot_evoked_pattern(EP_s,
                        quantity='dFoF',
                        behavior_split=False,
                        clustering='amplitude',
                        with_stim_inset=True,
                        with_responsiveness=True,
                        only_responsive=False,
                        n_min_trials=N_MIN_TRIALS,
                        vmin=-1, vmax=3,
                        fontsize=20,
                        columns=None):
    """
    one raster per stimulus condition (and per behavioral state), sessions pooled:
        trial-averaged, baseline-subtracted responses (rows: ROIs, ordered by "clustering")
        right strip: responsiveness of each ROI (red: positive, blue: negative,
                     white: not significant, grey: not tested)

    arguments: see evoked_patterns
    columns: output of evoked_patterns (not recomputed)

    returns fig, AX, columns
    """
    if columns is None:
        columns = evoked_patterns(EP_s, quantity=quantity, behavior_split=behavior_split,
                                  clustering=clustering, n_min_trials=n_min_trials,
                                  with_responsiveness=with_responsiveness,
                                  only_responsive=only_responsive)
    ep0 = EP_s[0]
    t, duration = ep0.t, ep0.time_duration[0]
    cmap = graywarm_cmap(vmin, vmax)

    fig, AX = pt.figure(axes=(len(columns), 1),
                        ax_scale=(2, 15),
                        right=6,
                        left=0.8,
                        wspace=2.5,
                        top=(5.5 if with_stim_inset else 2))
    AX = np.atleast_1d(AX).flatten()

    for ax, col in zip(AX, columns):
        n_rows = len(col['X'])
        n_used = [n for n in col['n_trials'] if n>=n_min_trials]
        title = col['label'] if col['label'] else\
                    short_name(str(getattr(ep0, 'protocol_name', '')))
        if col['state']!='all':
            title += '\n%s' % col['state']
        title += '\n%i trials, %i/%i sessions' % (sum(n_used), len(n_used), len(col['n_trials']))
        ax.set_title(title, y=1.31 if with_stim_inset else 1.08, fontsize=fontsize*0.6)

        if with_stim_inset:
            inset = pt.inset(ax, [0.1, 0.8, 0.8, 0.8])
            session, episode = col['stim']
            EP_s[session].plot_stim_picture(episode, ax=inset)
            inset.axis('off')

        if n_rows>0:
            ax.imshow(col['X'], cmap=cmap, aspect='auto', interpolation='none',
                      vmin=vmin, vmax=vmax, extent=(t[0], t[-1], 0, n_rows))
            if with_responsiveness:
                strip = ax.inset_axes([1.02, 0, 0.06, 1])
                sign = np.ma.masked_invalid(col['sign'][:, np.newaxis])
                strip.set_facecolor('lightgrey') # not tested
                strip.imshow(sign, cmap=SIGN_CMAP, vmin=-1, vmax=1, aspect='auto',
                             interpolation='none', extent=(0, 1, 0, n_rows))
                strip.axis('off')

        ax.axvline(0, linestyle='--', linewidth=0.5)
        ax.axvline(duration, linestyle='--', linewidth=0.5)
        trans = blended_transform_factory(ax.transData, ax.transAxes)
        ax.fill_between([0, duration], 1.02, 1.06, transform=trans, color="k", alpha=0.6,
                        linewidth=0, clip_on=False) # stimulus bar
        pt.set_plot(ax,
                    spines=['bottom'],
                    yticks=[0, n_rows],
                    ylabel='ROI',
                    xticks=np.arange(np.ceil(t[0]), t[-1]+1, 1),
                    xlabel='Time (s)',
                    xlim=[t[0], t[-1]],
                    fontsize=fontsize)
        ax.annotate(f"{n_rows}", xy=(-0.3, 0), fontsize=fontsize,
                    xycoords="axes fraction", clip_on=False)

    # one colorbar, right of the last column
    pt.bar_legend(AX[len(columns)-1],
                  colorbar_inset=dict(rect=[2.2, .1, .04, .8], facecolor=None),
                  colormap=cmap,
                  bar_legend_args={},
                  label='$\\Delta$F/F',
                  X=np.arange(vmin, vmax+0.5, 0.5),
                  bounds=[vmin, vmax],
                  orientation='vertical',
                  fontsize=fontsize)
    return fig, AX, columns
