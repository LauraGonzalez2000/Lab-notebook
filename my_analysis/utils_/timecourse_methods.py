"""
TIME COURSE OF THE EVOKED RESPONSES (dF/F or deconvolved), compared between datasets


    session_timecourses(data, protocol)  -> trial-averaged trace of every ROI of one session
        + its category (Positive / NS / Negative, test of Responsiveness_methods on the dF/F,
          whatever the quantity plotted)
    dataset_timecourses(data_s, protocol)
    response_metrics(...)  -> per ROI: early peak, late (sustained) level, latency to half-peak
    plot_timecourses       -> mean time course per dataset (positive and negative ROIs apart),
                              (optional inset: zoom on the onset, zoom_inset=True)
    compare_metrics, plot_metrics -> one value per session (mean over its ROIs), datasets
                              compared across sessions (Mann-Whitney / Kruskal-Wallis);
                              ROIs of a session are not independent samples
    plot_example           -> FOV + dF/F and deconvolved traces of a few ROIs

    condition_traces(data_s, protocol, rois, selection, behavior_split)
                           -> per session and stimulus condition: mean trace of the selected
                              ROIs ('positive', 'negative', 'responsive', 'NS', 'all'),
                              selected on the whole protocol or on each condition
    plot_condition_traces  -> grid of conditions (columns: parameter with most values),
                              mean +/- sem across sessions, conditions matched by label

Deconvolved traces: data.build_Deconvolved(Tau=TAU, quantity='dFoF') (OASIS, non-negative):
    sharper onsets, but a suppression only appears as a decrease of the baseline activity,
    so negative responses are weaker / less visible than in the dF/F
"""
import os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(HERE, '..', '..', 'physion', 'src'), os.path.join(HERE, '..')]
from physion.utils import plot_tools as pt
from physion.dataviz.imaging import show_CaImaging_FOV

import utils_.Responsiveness_methods as RM
from utils_.Responsiveness_methods import load_episodes, roi_responsiveness, stars
from utils_.protocol_names import short_name

EARLY = (0., 1.)        # s, window of the peak (from the stimulus onset)
QUANTITY_LABELS = {'dFoF': '$\\Delta$F/F', 'Deconvolved': 'deconv. (a.u.)'}


#################################################################################
# TRACES
#################################################################################

def session_timecourses(data, protocol, quantities=('dFoF', 'Deconvolved'), episode_cond=None):
    """
    trial-averaged traces of all the ROIs of one session

    episode_cond: function ep -> boolean array of the episodes to use (default: all)
    returns dict:
        't', 'duration' (stimulus, s), 'session', 'subject'
        quantity: array (nROIs, nTimes) for each quantity
        'category': array (nROIs) of 'Positive', 'NS', 'Negative' (test on the dF/F,
                    all the selected episodes pooled), None if not tested
    """
    ep = load_episodes(data, protocol, quantities=list(quantities))
    cond = np.ones(len(ep.dFoF), dtype=bool) if episode_cond is None else episode_cond(ep)
    test = roi_responsiveness(ep, episode_cond=cond, quantity='dFoF')
    sig, val = test['significant'][:, 0], test['value'][:, 0]
    category = np.where(sig, np.where(val>0, 'Positive', 'Negative'), 'NS').astype(object)
    if len(test['conditions'])==0:
        category[:] = None
    out = dict(t=np.asarray(ep.t), duration=float(ep.time_duration[0]),
               session=os.path.basename(str(getattr(data, 'filename', ''))),
               subject=data.metadata.get('subject_ID', ''), category=category,
               protocol=protocol)
    for q in quantities:
        out[q] = np.asarray(getattr(ep, q))[cond].mean(axis=0)
    return out

def dataset_timecourses(data_s, protocol, **kwargs):
    """ list of session_timecourses (sessions without the protocol are skipped) """
    out = []
    for data in data_s:
        try:
            out.append(session_timecourses(data, protocol, **kwargs))
        except ValueError as e:
            print(' [!!] %s skipped (%s)' % (getattr(data, 'filename', ''), str(e)[:80]))
    return out

def _baseline_subtracted(t, X):
    return X-X[:, t<0].mean(axis=1, keepdims=True)

def _category_mask(S, rois):
    """ ROIs of a session in the selection rois, same names as condition_traces:
        'positive', 'negative', 'responsive' (positive + negative), 'NS' or 'all' """
    c = S['category']
    masks = {'positive': lambda: c=='Positive', 'negative': lambda: c=='Negative',
             'responsive': lambda: np.isin(c, ['Positive', 'Negative']),
             'NS': lambda: c=='NS', 'all': lambda: np.ones(len(c), dtype=bool)}
    if rois not in masks:
        raise ValueError("ROI selection '%s' unknown, use one of %s" % (rois, list(masks)))
    return masks[rois]()

def _roi_traces(sessions, quantity, category, average_by='sessions'):
    """ (nSamples, nTimes): one trace per session (mean of its ROIs) or per ROI """
    traces = []
    for S in sessions:
        X = _baseline_subtracted(S['t'], S[quantity][_category_mask(S, category)])
        if len(X)==0:
            continue
        traces.append(X.mean(axis=0, keepdims=True) if average_by=='sessions' else X)
    return np.concatenate(traces) if len(traces) else np.zeros((0, len(sessions[0]['t'])))


#################################################################################
# METRICS
#################################################################################

def response_metrics(t, X, duration, early=EARLY, t_window=RM.T_WINDOW, sign=1):
    """
    per trace (baseline subtracted, sign=-1 for negative responses):
        'peak'   : extremum in the early window
        'late'   : mean over the last t_window s of the stimulus (sustained level)
        'late/peak': sustained / transient ratio
        'latency': first time the trace reaches half of its peak (in the early window)
    """
    X = sign*_baseline_subtracted(t, X)
    e = (t>=early[0]) & (t<=early[1])
    late = (t>=max(0, duration-t_window)) & (t<=duration)
    peak = X[:, e].max(axis=1)
    i_half = np.argmax(X[:, e]>=0.5*peak[:, None], axis=1)
    latency = np.where(peak>0, t[e][i_half], np.nan)
    late_level = X[:, late].mean(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.where(peak>0, late_level/peak, np.nan)
    return {'peak': sign*peak, 'late': sign*late_level, 'late/peak': ratio, 'latency': latency}

def compare_metrics(groups, quantity='dFoF', category='positive', **metric_args):
    """
    groups: {name: list of session_timecourses}
    category: 'positive', 'negative', 'responsive', 'NS' or 'all'
    returns {metric: {'values': {name: per-session means}, 'p': p-value across sessions,
                      'test': name of the test, 'n_rois': {name: n}}}
    """
    sign = -1 if category=='negative' else 1
    per_session = {name: [] for name in groups}
    n_rois = {name: 0 for name in groups}
    for name, sessions in groups.items():
        for S in sessions:
            m = _category_mask(S, category)
            if m.sum()==0:
                continue
            M = response_metrics(S['t'], S[quantity][m], S['duration'], sign=sign, **metric_args)
            per_session[name].append({k: np.nanmean(v) for k, v in M.items()})
            n_rois[name] += m.sum()
    out = {}
    for metric in ['peak', 'late', 'late/peak', 'latency']:
        values = {name: np.array([s[metric] for s in per_session[name]]) for name in groups}
        samples = [v[np.isfinite(v)] for v in values.values()]
        if sum(len(s)>1 for s in samples)<2:
            p, test = np.nan, ''
        elif len(samples)==2:
            p, test = stats.mannwhitneyu(*samples).pvalue, 'Mann-Whitney'
        else:
            p, test = stats.kruskal(*samples).pvalue, 'Kruskal-Wallis'
        out[metric] = dict(values=values, p=p, test=test, n_rois=n_rois)
    return out


#################################################################################
# PLOTS
#################################################################################

def plot(data_s, protocol, dataset='', rois=('all',), cells=None, SELECTION='protocol', BEHAVIOR_SPLIT=False,
         quantity='dFoF', **kwargs):
    """
    quantity: 'dFoF' or 'Deconvolved' (the ROIs are always selected on the dF/F)
    rois: 'positive', 'negative', 'responsive', 'NS', 'all' and/or the timing classes
          'ON', 'sustained', 'OFF', 'ON-OFF' (any case, see session_condition_traces)
    cells=None            : one figure, one color per ROI selection
    cells=('red','green') : each ROI selection split into red-labelled / green-only cells
                            (data.redcell, red-cell labelling GUI), one figure per selection
    """
    if isinstance(rois, str):           # 'ON' or ('ON') -> ('ON',)
        rois = (rois,)
    rois = [_roi_name(r) for r in rois]
    unknown = [r for r in rois if r not in ROI_SELECTIONS]
    if unknown:
        raise ValueError('ROI selection %s unknown, use any of %s' % (unknown, ROI_SELECTIONS))
    sessions = condition_traces(data_s, protocol, rois=rois, selection=SELECTION,
                                   behavior_split=BEHAVIOR_SPLIT, cells=cells, quantity=quantity)
    if len(sessions)==0:
        raise ValueError('no session to plot for %s (all skipped, see the messages above)' % protocol)
    title = '%s - %s, %s' % (dataset, protocol, quantity)
    if any(r!='all' for r in rois):     # ROIs chosen by the responsiveness test
        title += '\n(ROIs responsive %s)' % ('to the whole protocol' if SELECTION=='protocol'
                                             else 'to each condition separately')
    if not cells:
        fig, AX = plot_condition_traces(sessions, title=title, **kwargs)
        return fig, AX, sessions
    figs = {}
    for r in rois:
        figs[r] = plot_condition_traces(sessions, rois=['%s-%s' % (r, c) for c in cells],
                                           title='%s\n%s ROIs: red vs green cells' % (title, r),
                                           **kwargs)
    return figs, sessions


def plot_timecourses(groups, quantity='dFoF', categories=('positive', 'negative'),
                     average_by='sessions', norm=False, colors=None,
                     zoom_inset=True, zoom=(-0.2, 0.8)):
    """
    mean +/- sem time course of the responsive ROIs of each dataset,
        one panel per category

    categories: 'positive', 'negative', 'responsive' (positive + negative), 'NS' or 'all'
                (same names as condition_traces)
    average_by: 'sessions' (mean of each session, then across sessions) or 'ROIs'
    norm: divide by the peak of the mean trace (compare shapes, not amplitudes)
    zoom_inset: if True, inset with a zoom on the onset, over the time window zoom (s)
    """
    if isinstance(categories, str):     # 'all' or ('all') -> ('all',)
        categories = (categories,)
    if colors is None:
        colors = pt.plt.rcParams['axes.prop_cycle'].by_key()['color']
    fig, AX = pt.figure(axes=(len(categories), 1), ax_scale=(1.3, 1.2), wspace=2.2, top=1.5)
    AX = np.atleast_1d(AX)
    for ax, category in zip(AX, categories):
        zoom_ax = pt.inset(ax, [0.1, 0.62, 0.3, 0.33]) if (zoom_inset and zoom) else None # (over the baseline)
        duration = None
        for i, ((name, sessions), color) in enumerate(zip(groups.items(), colors)):
            if len(sessions)==0:
                continue
            t, duration = sessions[0]['t'], sessions[0]['duration']
            X = _roi_traces(sessions, quantity, category, average_by)
            if len(X)==0:
                continue
            mean, sem = X.mean(axis=0), (stats.sem(X, axis=0) if len(X)>1 else 0*X[0])
            if norm:
                scale = np.max(np.abs(mean[(t>=0) & (t<=duration)]))
                mean, sem = mean/scale, sem/scale
            pt.plot(t, mean, sy=sem, color=color, ax=ax, ms=1)
            if zoom_ax is not None:
                z = (t>=zoom[0]) & (t<=zoom[1])
                pt.plot(t[z], mean[z], sy=sem[z], color=color, ax=zoom_ax, ms=1)
            pt.annotate(ax, i*'\n'+'%s: %s=%i' % (name, 'N' if average_by=='sessions' else 'n',
                                                   len(X)),
                        (1.03, 1.), va='top', color=color, fontsize=6)
        if duration is not None:
            ax.axvspan(0, duration, color='lightgray', alpha=0.3, lw=0)
        ax.axhline(0, color='k', lw=0.3, ls=':')
        pt.set_plot(ax, xlabel='time (s)',
                    ylabel=('norm. ' if norm else '')+QUANTITY_LABELS.get(quantity, quantity),
                    fontsize=7)
        ax.set_title('%s ROIs' % category, color=SELECTION_COLORS.get(category, 'k'), fontsize=8)
        if zoom_ax is not None:
            zoom_ax.axvline(0, color='k', lw=0.3, ls=':')
            pt.set_plot(zoom_ax, ['bottom'], xticks=[0, 0.5], fontsize=5) # zoom: shape only
    protocol = next(iter(groups.values()))[0]['protocol'] if len(next(iter(groups.values()))) else ''
    fig.suptitle('%s, %s' % (short_name(protocol), quantity), fontsize=8)
    return fig, AX


def plot_metrics(comparison, colors=None, title=''):
    """ one panel per metric: per-session values (dots) and mean +/- sem (bars) per dataset """
    if colors is None:
        colors = pt.plt.rcParams['axes.prop_cycle'].by_key()['color']
    metrics = list(comparison)
    fig, AX = pt.figure(axes=(len(metrics), 1), ax_scale=(0.6, 1.), wspace=2., top=2.5)
    rng = np.random.default_rng(0)
    for ax, metric in zip(AX, metrics):
        C = comparison[metric]
        names = list(C['values'])
        for i, (name, color) in enumerate(zip(names, colors)):
            v = C['values'][name]
            v = v[np.isfinite(v)]
            if len(v)==0:
                continue
            ax.bar(i, v.mean(), yerr=stats.sem(v) if len(v)>1 else 0, color=color, alpha=0.4,
                   width=0.7)
            ax.plot(i+rng.uniform(-0.15, 0.15, len(v)), v, 'o', color=color, ms=2)
        pt.set_plot(ax, xticks=range(len(names)), xticks_labels=names, xticks_rotation=60,
                    fontsize=6)
        ax.set_title('%s\n%s' % (metric+(' (s)' if metric=='latency' else ''), stars(C['p'], ns='n.s.')),
                     fontsize=7)
    fig.suptitle(title+'  (one dot per session)', fontsize=7, y=1.05)
    return fig, AX


def plot_example(data, rois, tlim, protocol=None, quantities=('dFoF', 'Deconvolved'), NL=3):
    """
    FOV with the chosen ROIs + their traces over tlim (s), one row per ROI
        (dF/F in black, deconvolved in color, rescaled), stimulus episodes shaded
    """
    fig = pt.plt.figure(figsize=(7, 0.35*len(rois)+1.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 3], wspace=0.15)
    ax_fov, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    AX = [ax_fov, ax]
    show_CaImaging_FOV(data, NL=NL, ax=ax_fov, roiIndex=[int(data.valid_roiIndices[r]) for r in rois],
                       roi_colors={int(data.valid_roiIndices[r]): 'w' for r in rois},
                       with_annotation=False)
    t = data.t_dFoF
    m = (t>=tlim[0]) & (t<=tlim[1])
    stim = data.nwbfile.stimulus
    starts = stim['time_start_realigned'].data[:]
    stops = starts+stim['time_duration'].data[:]
    if protocol is not None:
        from utils_.protocol_names import protocol_name
        pid = list(data.protocols).index(protocol_name(data, protocol))
        keep = stim['protocol_id'].data[:]==pid
        starts, stops = starts[keep], stops[keep]
    for t1, t2 in zip(starts, stops):
        if t2>tlim[0] and t1<tlim[1]:
            ax.axvspan(max(t1, tlim[0]), min(t2, tlim[1]), color='lightgray', alpha=0.5, lw=0)
    for i, r in enumerate(rois):
        y = data.dFoF[r, m]
        span = max(np.ptp(y), 1e-6)
        ax.plot(t[m], len(rois)-1-i+(y-y.min())/span*0.9, 'k-', lw=0.5)
        if 'Deconvolved' in quantities:
            d = data.Deconvolved[r, m]
            ax.plot(t[m], len(rois)-1-i+d/max(d.max(), 1e-6)*0.9, '-', color='tab:green', lw=0.4,
                    alpha=0.7)
        ax.annotate('ROI %i ' % (r+1), (tlim[0], len(rois)-1-i+0.4), ha='right', fontsize=6)
    pt.set_plot(ax, ['bottom'], xlabel='time (s)', fontsize=7)
    ax.set_xlim(tlim)
    return fig, AX


#################################################################################
# MEAN TRACES PER STIMULUS CONDITION
#################################################################################
import itertools
from utils_.Responsiveness_methods import condition_label, behavioral_states, classify,\
        roi_timing, timing_classes, TIMING_COLORS, TAU

# timing classes (Responsiveness_methods, TIMING section): increase of the deconvolved activity
#   after the onset (ON), at the end of the stimulus (sustained), after the offset (OFF)
TIMING_SELECTIONS = ['ON', 'sustained', 'OFF', 'ON-OFF']
ROI_SELECTIONS = ['positive', 'negative', 'responsive', 'NS', 'all']+TIMING_SELECTIONS
SELECTION_COLORS = {'positive': '#b40426', 'negative': '#3b4cc0', 'responsive': 'tab:purple',
                    'NS': '#9e9e9e', 'all': 'k',
                    **{r: TIMING_COLORS[r] for r in TIMING_SELECTIONS}}
STATE_STYLES = {'all': '-', 'REST': '-', 'ACT': '--'}
CELL_COLORS = {'red': '#d62728', 'green': '#2ca02c'}   # red-labelled cells (e.g. KO) / green only


def _roi_name(r):
    """ timing selections whatever the case: 'SUSTAINED' -> 'sustained', 'on' -> 'ON' """
    names = {s.lower(): s for s in TIMING_SELECTIONS}
    return names.get(r.lower(), r)


def _roi_masks(significant, value, rois, timing=None):
    """ {selection: boolean mask of the ROIs}
        timing: roi_timing output, needed for the timing selections (ON, sustained, ...) """
    sig = np.nan_to_num(significant)==1
    masks = {'positive': sig & (value>0), 'negative': sig & (value<0), 'responsive': sig,
             'NS': np.isfinite(significant) & ~sig, 'all': np.ones(len(sig), dtype=bool)}
    if timing is not None:
        pos, neg, _ = classify(sig, value)
        classes = timing_classes(timing, pos, neg)
        masks.update({r: classes==r for r in TIMING_SELECTIONS})
    unknown = [r for r in rois if r not in masks]
    if unknown:
        raise ValueError('ROI selection %s unknown, use any of %s' % (unknown, ROI_SELECTIONS))
    return {r: masks[r] for r in rois}


def _cell_masks(data, cells, nROIs):
    """ {cell group: boolean mask} from the red-cell labels; {None: None} if cells is None """
    if not cells:
        return {None: None}
    red = np.asarray(getattr(data, 'redcell', np.zeros(nROIs)), dtype=bool)
    if len(red)!=nROIs:
        raise ValueError('redcell labels (%i) do not match the ROIs (%i)' % (len(red), nROIs))
    groups = {'red': red, 'green': ~red}
    return {c: groups[c] for c in cells}


def _split_key(r):
    """ 'positive-red' -> ('positive', 'red'), 'positive' -> ('positive', None) """
    sel, _, cell = r.rpartition('-')
    return (sel, cell) if cell in CELL_COLORS else (r, None)


def _key_color(r):
    """ color of a trace: cell group if split by cells, ROI selection otherwise """
    sel, cell = _split_key(r)
    return CELL_COLORS[cell] if cell else SELECTION_COLORS[sel]


def session_condition_traces(data, protocol, rois=('positive', 'negative'),
                             selection='protocol', behavior_split=False,
                             quantity='dFoF', 
                             test_quantity='dFoF', baseline=True, cells=None):
    """
    mean trace of the selected ROIs of one session, for each stimulus condition

    rois: any of 'positive', 'negative', 'responsive' (positive and negative together),
          'NS', 'all', or timing classes (any case): 'ON', 'sustained', 'OFF', 'ON-OFF'
          (increase of the deconvolved activity in the windows of Responsiveness_methods,
          on the same episodes as the test; data.Deconvolved built from the dF/F if needed)
    selection: 'protocol'  -> ROIs responsive to the protocol (all its episodes pooled),
                              the same ROIs in every condition (e.g. contrast series)
               'condition' -> ROIs responsive to each condition separately
    behavior_split: ACT / REST episodes separately (state 'all' otherwise)
    quantity: trace plotted, 'dFoF' or 'Deconvolved' (built from the dF/F if not there yet)
    test_quantity: quantity of the responsiveness test selecting the ROIs (default dF/F,
                   whatever the quantity plotted: the same ROIs for dF/F and deconvolved)
    baseline: subtract the pre-stimulus mean of each ROI
    cells: None (all ROIs) or any of 'red', 'green' -> each ROI selection split into red-labelled
           cells (data.redcell) and green-only cells, keys 'positive-red', 'positive-green', ...

    returns dict: 't', 'duration', 'split_keys', 'quantity', 'conditions' {label: {key: value}},
        'traces' {(label, roi_selection, state): (mean trace over the ROIs, nROIs)}
    """
    rois = [_roi_name(r) for r in rois]
    with_timing = any(r in TIMING_SELECTIONS for r in rois)
    if (with_timing or quantity=='Deconvolved') and not hasattr(data, 'Deconvolved'):
        data.build_Deconvolved(Tau=TAU, quantity='dFoF')
    ep = load_episodes(data, protocol,
                       quantities=list(dict.fromkeys([quantity, test_quantity]+
                                                     (['Deconvolved'] if with_timing else [])))+\
                               (['running'] if behavior_split else []))
    t = np.asarray(ep.t)
    resp = np.asarray(getattr(ep, quantity))
    if baseline:
        resp = resp-resp[:, :, t<0].mean(axis=-1, keepdims=True)
    states = behavioral_states(ep, behavior_split=behavior_split)
    split_keys = [k for k in ep.varied_parameters if k!='repeat']
    combos = list(itertools.product(*[ep.varied_parameters[k] for k in split_keys])) or [()]

    def timing(episode_cond):
        """ timing test on the same episodes as the responsiveness test """
        return roi_timing(ep, quantity='Deconvolved', episode_cond=episode_cond) \
                if with_timing else None

    tests = {}
    for state, cond in states.items():
        if selection=='protocol':
            T = roi_responsiveness(ep, episode_cond=cond, quantity=test_quantity)
            tests[state] = {None: _roi_masks(T['significant'][:, 0], T['value'][:, 0], rois,
                                             timing(cond))} if len(T['conditions']) else {}
        else:
            T = roi_responsiveness(ep, episode_cond=cond, repetition_keys=['repeat'],
                                   quantity=test_quantity)
            tests[state] = {}
            for j, c in enumerate(T['conditions']):
                c_cond = ep.find_episode_cond(key=list(c), value=list(c.values())) if len(c)\
                        else np.ones(len(resp), dtype=bool)
                if cond is not None:
                    c_cond = c_cond & np.asarray(cond, dtype=bool)
                tests[state][condition_label(c)] = _roi_masks(T['significant'][:, j],
                                                              T['value'][:, j], rois,
                                                              timing(c_cond))

    cell_masks = _cell_masks(data, cells, resp.shape[1])
    out = dict(t=t, duration=float(ep.time_duration[0]), split_keys=split_keys,
               quantity=quantity, conditions={}, traces={})
    for combo in combos:
        c = dict(zip(split_keys, combo))
        label = condition_label(c)
        out['conditions'][label] = c
        cond = ep.find_episode_cond(key=split_keys, value=list(combo)) if split_keys else\
                np.ones(len(resp), dtype=bool)
        for state, state_cond in states.items():
            episodes = cond if state_cond is None else (cond & state_cond)
            masks = tests[state].get(None if selection=='protocol' else label)
            if masks is None or episodes.sum()==0:
                continue
            roi_traces = resp[episodes].mean(axis=0) # (nROIs, nTimes)
            for r, m in masks.items():
                for cell, cm in cell_masks.items():
                    mm = m if cm is None else (m & cm)
                    if mm.sum()>0:
                        out['traces'][(label, r if cell is None else '%s-%s' % (r, cell), state)] =\
                                (roi_traces[mm].mean(axis=0), int(mm.sum()))
    return out


def condition_traces(data_s, protocol, **kwargs):
    """ session_condition_traces of every session (sessions without the protocol skipped) """
    out = []
    for data in data_s:
        try:
            out.append(session_condition_traces(data, protocol, **kwargs))
        except ValueError as e:
            print(' [!!] %s skipped (%s)' % (getattr(data, 'filename', ''), str(e)[:80]))
    return out


def _grid(conditions, split_keys):
    """ columns: values of the parameter with most values, rows: the other combinations """
    if len(split_keys)==0:
        return [[label] for label in conditions], [''], ['']
    n_values = {k: len({str(c[k]) for c in conditions.values()}) for k in split_keys}
    col_key = max(split_keys, key=lambda k: n_values[k])
    row_keys = [k for k in split_keys if k!=col_key]
    col_values = sorted({c[col_key] for c in conditions.values()})
    row_values = sorted({tuple(c[k] for k in row_keys) for c in conditions.values()})
    grid = [[next((l for l, c in conditions.items()
                   if c[col_key]==cv and tuple(c[k] for k in row_keys)==rv), None)
             for cv in col_values] for rv in row_values]
    col_names = ['%s=%s' % (col_key, ('%.2f' % v).rstrip('0').rstrip('.')
                            if isinstance(v, (float, np.floating)) else v) for v in col_values]
    row_names = [', '.join('%s=%s' % (k, ('%.2f' % v).rstrip('0').rstrip('.')
                                      if isinstance(v, (float, np.floating)) else v)
                           for k, v in zip(row_keys, rv)) for rv in row_values]
    return grid, col_names, row_names


def plot_condition_traces(sessions, rois=None, states=None, ylim=None, title='',
                          ax_scale=(0.9, 0.9)):
    """
    grid of the mean +/- sem (across sessions) traces per stimulus condition,
        one color per ROI selection (or per cell group, red / green, if split by cells),
        line style per behavioral state
        (each session contributes the mean of its selected ROIs; conditions matched by label)
    rois: the trace keys to plot (e.g. ['positive-red', 'positive-green']), all by default
    legend: number of sessions / ROIs of the first panel
    """
    conditions, split_keys = {}, sessions[0]['split_keys']
    for S in sessions:
        conditions.update(S['conditions'])
    keys = {k for S in sessions for k in S['traces']}
    order = lambda r: (ROI_SELECTIONS.index(_split_key(r)[0]), list(CELL_COLORS).index(_split_key(r)[1])
                       if _split_key(r)[1] else -1)
    rois = rois or sorted({k[1] for k in keys}, key=order)
    states = states or sorted({k[2] for k in keys}, key=['all', 'REST', 'ACT'].index)
    grid, col_names, row_names = _grid(conditions, split_keys)
    nrows, ncols = len(grid), len(grid[0])
    fig, AX = pt.figure(axes=(ncols, nrows), ax_scale=ax_scale, wspace=0.4, hspace=0.6,
                        top=2.+1.2*title.count('\n'), left=1.5)
    AX = np.array(AX, dtype=object).reshape(nrows, ncols)
    t, duration = sessions[0]['t'], sessions[0]['duration']
    lims, counts = [np.inf, -np.inf], []
    for i in range(nrows):
        for j in range(ncols):
            ax, label = AX[i][j], grid[i][j]
            ax.axvspan(0, duration, color='lightgray', alpha=0.4, lw=0)
            ax.axhline(0, color='k', lw=0.3, ls=':')
            n_text = []
            for r in rois:
                for state in states:
                    X = [S['traces'][(label, r, state)] for S in sessions
                         if (label, r, state) in S['traces']]
                    if len(X)==0:
                        continue
                    traces = np.array([x[0] for x in X])
                    mean = traces.mean(axis=0)
                    sem = stats.sem(traces, axis=0) if len(traces)>1 else 0*mean
                    color = _key_color(r)
                    ax.plot(t, mean, STATE_STYLES[state], color=color, lw=0.8)
                    ax.fill_between(t, mean-sem, mean+sem, color=color, alpha=0.2, lw=0)
                    lims = [min(lims[0], np.min(mean-sem)), max(lims[1], np.max(mean+sem))]
                    n_text.append(('%s%s: N=%i, n=%i' % (r, '' if state=='all' else ' '+state,
                                                         len(X), sum(x[1] for x in X)),
                                   color))
            counts.append(n_text)
            pt.set_plot(ax, ['left', 'bottom'] if j==0 else ['bottom'],
                        xticks=[0, round(duration, 1)],
                        xlabel='time (s)' if i==nrows-1 else '',
                        ylabel=(row_names[i]+'\n' if row_names[i] else '')+\
                                QUANTITY_LABELS.get(sessions[0].get('quantity', 'dFoF'),
                                                    sessions[0].get('quantity', 'dFoF'))
                        if j==0 else '', fontsize=6)
            if i==0:
                ax.set_title(col_names[j], fontsize=6)
    # numbers of sessions (N) / ROIs (n): once if the same in every panel (selection='protocol')
    #   (color square + black text; right of the first row if the same in every panel)
    same = all(c==counts[0] for c in counts)
    for ax, n_text in zip([AX[0][-1]] if same else AX.flatten(), counts[:1] if same else counts):
        x0, dy, fs = (1.08, 0.13, 5) if same else (0.02, 0.11, 4.5)
        for k, (txt, color) in enumerate(n_text):
            ax.annotate('■', (x0, 0.98-dy*k), xycoords='axes fraction', va='top',
                        fontsize=fs+1, color=color, annotation_clip=False)
            ax.annotate(txt, (x0+0.1, 0.98-dy*k), xycoords='axes fraction', va='top',
                        fontsize=fs, color='k', annotation_clip=False)
    if not np.isfinite(lims).all():          # nothing to plot (e.g. no ROI of that selection)
        lims = [-1, 1]
    ylim = ylim or [lims[0]-0.05*(lims[1]-lims[0]), lims[1]+0.05*(lims[1]-lims[0])]
    for ax in AX.flatten():
        ax.set_ylim(ylim)
        ax.set_xlim([t[0], t[-1]])
    fig.suptitle(title, fontsize=8)
    return fig, AX
