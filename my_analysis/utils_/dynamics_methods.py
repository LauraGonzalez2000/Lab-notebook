"""
RESPONSIVENESS DYNAMICS: how the response of each ROI changes across stimuli and states

    response_table(data_s, protocols, ...)  -> ONE pass over the sessions and protocols:
        for every ROI, every stimulus and every behavioral state (all / ACT / REST):
        response value, significance, category (Positive / NS / Negative)
        (test of Responsiveness_methods), optionally saved to / read from a cache file

    then, from the table (no recomputation):
        plot_alluvial          : categories of the ROIs for two stimuli (or two states)
        plot_value_raster      : response value of every ROI for every stimulus
        stimulus_similarity    : correlation (across ROIs) of the responses to two stimuli
        plot_similarity
        act_rest_similarity_test, plot_act_rest_test : ACT vs REST response vectors,
                                 compared to shuffled stimulus pairs (permutation test)

Columns of the table:
    split=False : one column per protocol (all its episodes pooled)
    split=True  : one column per stimulus condition ("protocol | contrast=0.6", ...)
    conditions are matched between sessions by their parameter values;
    a ROI/condition that could not be tested (too few episodes) is NaN, never dropped
"""
import os, sys, pickle
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(HERE, '..', '..', 'physion', 'src'), os.path.join(HERE, '..')]
from physion.utils import plot_tools as pt

import utils_.Responsiveness_methods as RM
from utils_.Responsiveness_methods import load_episodes, roi_responsiveness, behavioral_states,\
        condition_label
from utils_.protocol_names import short_name
from utils_.raster_methods import graywarm_cmap, nonlinear_cmap
import utils_.alluvial_plot as alluvial

STATES = ['all', 'ACT', 'REST']
CATEGORIES = ['Negative', 'NS', 'Positive']
CATEGORY_COLORS = ["#3b4cc0", "#bdbbbb", "#b40426"] # negative, NS, positive


#################################################################################
# THE TABLE
#################################################################################

def _test_settings():
    return dict(ALPHA=RM.ALPHA, T_WINDOW=RM.T_WINDOW, PRESTIM=RM.PRESTIM,
                N_MIN_EPISODES=RM.N_MIN_EPISODES, RUNNING_THRESHOLD=RM.RUNNING_THRESHOLD)


def response_table(data_s, protocols, quantity='dFoF', cache_file=None, verbose=True):
    """
    response of every ROI of every session, for every protocol / stimulus condition and
        behavioral state, built in one pass (the episodes of each session and protocol are
        built once)

    data_s: list of Data (dFoF built)
    protocols: protocol names (any name of protocol_names.py)
    cache_file: if given, the table is read from that file when it was computed with the same
        files, protocols and test settings, otherwise computed and saved there

    returns a dict:
        'files', 'protocols', 'settings'
        'rois'  : array (nROIs, 2): session index, ROI index in the session
        'pooled', 'split' : dicts with
            'columns'     : list of dicts {'protocol', 'label', 'condition'}
            'value'       : {state: array (nROIs, nColumns)}  (NaN: not tested)
            'significant' : {state: array (nROIs, nColumns)}  (NaN: not tested)
    """
    files = [str(getattr(d, 'filename', i)) for i, d in enumerate(data_s)]
    key = dict(files=files, protocols=list(protocols), settings=_test_settings())
    if cache_file is not None and os.path.isfile(cache_file):
        with open(cache_file, 'rb') as f:
            table = pickle.load(f)
        if all(table.get(k)==v for k, v in key.items()):
            if verbose:
                print(' table read from "%s"' % cache_file)
            return table
        if verbose:
            print(' cache "%s" computed with other files/protocols/settings -> recomputed' % cache_file)

    nROIs = [d.nROIs for d in data_s]
    offsets = np.concatenate([[0], np.cumsum(nROIs)])
    rois = np.array([(s, i) for s, n in enumerate(nROIs) for i in range(n)])

    # per protocol and session: {mode: {state: roi_responsiveness output}}
    results = {}
    for p in protocols:
        results[p] = []
        for s, data in enumerate(data_s):
            try:
                ep = load_episodes(data, p, quantities=[quantity, 'running'])
            except ValueError as e:
                print(' [!!] %s: session %i skipped (%s)' % (p, s, str(e)[:100]))
                results[p].append(None)
                continue
            states = behavioral_states(ep, behavior_split=True)
            states['all'] = None
            results[p].append({mode: {state: roi_responsiveness(ep, episode_cond=states[state],
                                                                repetition_keys=keys,
                                                                quantity=quantity)
                                      for state in STATES}
                               for mode, keys in [('pooled', None), ('split', ['repeat'])]})
        if verbose:
            print(' %s: done (%i sessions)' % (short_name(p), sum(r is not None for r in results[p])))

    table = dict(key, rois=rois)
    for mode in ['pooled', 'split']:
        columns = []
        for p in protocols:
            conditions = {}
            for r in results[p]:
                if r is not None:
                    for c in r[mode]['all']['conditions']:
                        conditions.setdefault(condition_label(c), c)
            for label in sorted(conditions, key=lambda l: tuple(conditions[l].values())):
                columns.append(dict(protocol=p, label=label, condition=conditions[label]))
        value = {st: np.full((len(rois), len(columns)), np.nan) for st in STATES}
        significant = {st: np.full((len(rois), len(columns)), np.nan) for st in STATES}
        for j, col in enumerate(columns):
            for s, r in enumerate(results[col['protocol']]):
                if r is None:
                    continue
                for st in STATES:
                    res = r[mode][st]
                    k = [i for i, c in enumerate(res['conditions'])
                         if condition_label(c)==col['label']]
                    if len(k)>0:
                        rows = slice(offsets[s], offsets[s+1])
                        value[st][rows, j] = res['value'][:, k[0]]
                        significant[st][rows, j] = res['significant'][:, k[0]]
        table[mode] = dict(columns=columns, value=value, significant=significant)

    if cache_file is not None:
        os.makedirs(os.path.dirname(os.path.abspath(cache_file)), exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump(table, f)
        if verbose:
            print(' table saved in "%s"' % cache_file)
    return table


def column_names(table, split=False):
    """ "static-patch", "drifting-grating | contrast=0.6", ... """
    return ['%s%s' % (short_name(c['protocol']), ' | '+c['label'] if c['label'] else '')
            for c in table['split' if split else 'pooled']['columns']]


def column_index(table, protocol, condition='', split=False):
    """ index of the column of "protocol" (any of its names) and condition label """
    for j, c in enumerate(table['split' if split else 'pooled']['columns']):
        if short_name(c['protocol'])==short_name(protocol) and (not split or c['label']==condition):
            return j
    raise ValueError('column "%s %s" not in the table, columns: %s' %
                     (protocol, condition, column_names(table, split)))


def categories(table, state='all', split=False):
    """ array (nROIs, nColumns) of 'Positive', 'NS', 'Negative' (None: not tested) """
    t = table['split' if split else 'pooled']
    sig, val = t['significant'][state], t['value'][state]
    cat = np.full(sig.shape, None, dtype=object)
    tested = np.isfinite(sig)
    cat[tested & (sig==0)] = 'NS'
    cat[tested & (sig==1) & (val>0)] = 'Positive'
    cat[tested & (sig==1) & (val<0)] = 'Negative'
    return cat


#################################################################################
# ALLUVIAL
#################################################################################

def alluvial_input(table, col1, col2, state1='all', state2=None, split=False):
    """
    number of ROIs going from each category in column col1 (state1) to each category in
        column col2 (state2, = state1 by default); only the ROIs tested in both
    """
    state2 = state1 if state2 is None else state2
    c1 = categories(table, state1, split)[:, col1]
    c2 = categories(table, state2, split)[:, col2]
    both = np.array([a is not None and b is not None for a, b in zip(c1, c2)], dtype=bool)
    input_data = {src: {dst+'_': int(np.sum((c1==src) & (c2==dst) & both)) for dst in CATEGORIES}
                  for src in CATEGORIES}
    return input_data, int(np.sum(both))


def plot_alluvial(table, col1, col2, state1='all', state2=None, split=False):
    """
    categories (Negative / NS / Positive) of the ROIs in two columns (or two states),
        col1, col2: column indices (see column_index) -- returns fig, ax
    """
    state2 = state1 if state2 is None else state2
    input_data, n = alluvial_input(table, col1, col2, state1, state2, split)
    ax = alluvial.plot(input_data, colors=CATEGORY_COLORS,
                       src_label_override=CATEGORIES,
                       dst_label_override=[c+'_' for c in CATEGORIES],
                       h_gap_frac=0.03, v_gap_frac=0.2)
    fig = ax.get_figure()
    fig.set_size_inches(5, 5)
    names = column_names(table, split)
    for x, j, st in [(0.1, col1, state1), (0.9, col2, state2)]:
        ax.text(x, -0.15, names[j]+('' if st=='all' else '\n'+st),
                ha="center", va="top", transform=ax.transAxes)
    ax.set_title('%i ROIs tested in both' % n)
    return fig, ax


#################################################################################
# RASTER OF THE RESPONSE VALUES
#################################################################################

def plot_value_raster(table, state='all', split=True, vmin=-1, vmax=3, sort_by=None):
    """
    response value (post - pre) of every ROI (rows) for every stimulus (columns),
        white: not tested; sort_by: column index to sort the rows (decreasing), or None
    returns fig, ax
    """
    t = table['split' if split else 'pooled']
    V = t['value'][state]
    order = np.arange(len(V)) if sort_by is None else\
            np.argsort(-np.nan_to_num(V[:, sort_by], nan=-np.inf))
    fig, ax = pt.figure(ax_scale=(0.15*V.shape[1]+0.5, 8))
    cmap = graywarm_cmap(vmin, vmax)
    ax.imshow(np.ma.masked_invalid(V[order]), aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax,
              interpolation='nearest')
    _protocol_separators(ax, t['columns'], rows=False)
    pt.bar_legend(ax, colorbar_inset=dict(rect=[1.1, .1, .04, .8], facecolor=None),
                  colormap=cmap, label='response (post-pre)', bounds=[vmin, vmax],
                  X=np.arange(vmin, vmax+0.5, 0.5))
    pt.set_plot(ax, spines=['bottom', 'left'], yticks=[0, len(V)], ylabel='ROI',
                xticks=range(V.shape[1]), xticks_labels=column_names(table, split),
                xticks_rotation=90, fontsize=6)
    ax.set_title(state)
    return fig, ax


def _protocol_separators(ax, columns, rows=True):
    """ lines between the columns of different protocols """
    for j in range(1, len(columns)):
        if columns[j]['protocol']!=columns[j-1]['protocol']:
            ax.axvline(j-0.5, color='k', lw=0.5)
            if rows:
                ax.axhline(j-0.5, color='k', lw=0.5)


#################################################################################
# STIMULUS SIMILARITY
#################################################################################

def _pairwise_corr(A, B):
    """ correlation between the columns of A and B (rows: ROIs), ROIs finite in both """
    C = np.full((A.shape[1], B.shape[1]), np.nan)
    for i in range(A.shape[1]):
        for j in range(B.shape[1]):
            ok = np.isfinite(A[:, i]) & np.isfinite(B[:, j])
            if np.sum(ok)>2 and np.std(A[ok, i])>0 and np.std(B[ok, j])>0:
                C[i, j] = np.corrcoef(A[ok, i], B[ok, j])[0, 1]
    return C


def stimulus_similarity(table, state_a='all', state_b=None, split=True):
    """
    correlation, across ROIs, of the response values to stimulus i (state_a) and stimulus j
        (state_b, = state_a by default) -> array (nColumns, nColumns)
    """
    t = table['split' if split else 'pooled']
    state_b = state_a if state_b is None else state_b
    return _pairwise_corr(t['value'][state_a], t['value'][state_b])


def plot_similarity(table, similarity, split=True, title='', separators=True):
    """ heatmap of a stimulus x stimulus similarity matrix -- returns fig, ax """
    names = column_names(table, split)
    fig, ax = pt.figure(ax_scale=(0.15*len(names)+1, 0.15*len(names)+1))
    vmin, vmax = -1, 1
    ax.imshow(similarity, aspect='equal', cmap=nonlinear_cmap(plt.cm.PiYG, vmin, vmax, exp=0.7),
              vmin=vmin, vmax=vmax, interpolation='nearest')
    if separators:
        _protocol_separators(ax, table['split' if split else 'pooled']['columns'])
    pt.bar_legend(ax, colorbar_inset=dict(rect=[1.1, .1, .04, .8]),
                  colormap=nonlinear_cmap(plt.cm.PiYG, vmin, vmax, exp=0.7),
                  bounds=[vmin, vmax], ticks=[vmin, 0, vmax], label='correlation')
    pt.set_plot(ax, spines=['bottom', 'left'], yticks=range(len(names)), yticks_labels=names,
                xticks=range(len(names)), xticks_labels=names, xticks_rotation=90, fontsize=5)
    ax.set_title(title)
    return fig, ax


def act_rest_similarity_test(table, split=True, n_shuffles=1000, seed=0):
    """
    is the population response to a stimulus similar in ACT and REST?
        real   : correlation (across ROIs) of the ACT and REST responses to the same stimulus
        null   : correlation of the ACT response to a stimulus and the REST response to a
                 randomly assigned stimulus (columns of REST shuffled, n_shuffles times)

    returns dict:
        'real'   : array (nColumns,)
        'null'   : array (n_shuffles, nColumns)
        'p'      : per stimulus, fraction of null correlations >= real
        'p_mean' : same for the mean over stimuli
    """
    t = table['split' if split else 'pooled']
    act, rest = t['value']['ACT'], t['value']['REST']
    C = _pairwise_corr(act, rest) # all ACT x REST pairs, computed once
    real = np.diag(C)
    rng = np.random.default_rng(seed)
    n = C.shape[0]
    null = np.array([C[np.arange(n), rng.permutation(n)] for _ in range(n_shuffles)])
    with np.errstate(invalid='ignore'):
        p = np.mean(null >= real[np.newaxis, :], axis=0)
        p_mean = np.mean(np.nanmean(null, axis=1) >= np.nanmean(real))
    p[~np.isfinite(real)] = np.nan
    return dict(real=real, null=null, p=p, p_mean=p_mean, similarity=C)


def plot_act_rest_test(table, test, split=True):
    """ real ACT-REST correlation per stimulus vs the null distribution (5-95%) -- fig, ax """
    names = column_names(table, split)
    x = np.arange(len(names))
    fig, ax = pt.figure(ax_scale=(0.15*len(names)+1, 1.5))
    low, high = np.nanpercentile(test['null'], [5, 95], axis=0)
    ax.fill_between(x, low, high, color='grey', alpha=0.3, lw=0, label='shuffled 5-95%')
    ax.plot(x, np.nanmedian(test['null'], axis=0), color='grey', lw=1)
    ax.plot(x, test['real'], 'o', color='k', ms=3, label='same stimulus')
    for xi, (r, p) in enumerate(zip(test['real'], test['p'])):
        if np.isfinite(p) and p<0.05:
            ax.annotate('*', (xi, r), ha='center', va='bottom', fontsize=8)
    pt.set_plot(ax, ylabel='ACT vs REST\ncorrelation', xticks=x, xticks_labels=names,
                xticks_rotation=90, fontsize=6, ylim=[-1, 1])
    ax.set_title('mean over stimuli: p=%.3f (%i shuffles)' % (test['p_mean'], len(test['null'])),
                 fontsize=7)
    return fig, ax
