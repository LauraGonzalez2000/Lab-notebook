"""
RESPONSIVENESS OF THE ROIs TO THE VISUAL STIMULI

One statistical test everywhere (constants below):
    per ROI and per stimulus condition, two-sided t-test between
        - the T_WINDOW s before the stimulus onset            [-T_WINDOW, 0]
        - the last T_WINDOW s of the stimulus                 [duration-T_WINDOW, duration]
    significance ALPHA, conditions with fewer than N_MIN_EPISODES episodes are not tested
    -> positive (significant, response > baseline), negative (significant, response < baseline)
       or not significant

    the episodes need a pre-stimulus window of at least T_WINDOW: use `load_episodes`
    (pre-stimulus window PRESTIM, and the protocol name of each file, see protocol_names.py)

Organisation:
    1. COMPUTATION (no figure)
        load_episodes, roi_responsiveness, classify, session_responsiveness,
        pool_sessions, responsiveness_per_protocol,
        classified_traces, negative_fraction_per_session,
        timing (ON / sustained / OFF, on the deconvolved): roi_timing, session_timing,
        timing_per_protocol
    2. PLOTS (from the numbers of 1.)
        plot_pie, plot_responsiveness_per_protocol, plot_timing_per_protocol,
        study_responsiveness, plot_traces_by_responsiveness, plot_negative_fraction,
        plot_resp_vs_param, ...
    3. FORMER FUNCTIONS (same names and arguments, used by other scripts), built on 1.
        calc_responsiveness2, compute_responsiveness, plot_protocol_responsiveness,
        plot_responsiveness2_per_protocol, plot_responsiveness2_of_protocol,
        get_vals_resp_vs_param, plot_contrast_responsiveness_

Averages over several sessions ("by_average"):
    'ROI'     : all the ROIs of all the sessions pooled
    'session' : fraction per session, then mean +/- SEM across sessions
    a session only contributes to a condition (or behavioral state) where it has enough
    episodes to be tested (N_MIN_EPISODES), otherwise it is left out of that condition
"""
import os, sys, itertools
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(HERE, '..', '..', 'physion', 'src'), # physion src code
             os.path.join(HERE, '..')]                          # my_analysis (utils_)
from physion.utils import plot_tools as pt
from physion.analysis.episodes.trial_statistics import pre_post_statistics
from physion.analysis.episodes.build import EpisodeData
from physion.analysis.read_NWB import Data

from utils_.protocol_names import protocol_name, short_name
from utils_.General_overview_episodes import compute_high_arousal_cond

# THE TEST ######################################################################
ALPHA = 0.05            # significance threshold
T_WINDOW = 1.5          # s, duration of the baseline and response windows
PRESTIM = 2.            # s, pre-stimulus window of the episodes (>= T_WINDOW)
N_MIN_EPISODES = 5      # minimum number of episodes for a condition to be tested
RUNNING_THRESHOLD = 0.1 # cm/s, mean running speed during the stimulus for ACT episodes

COLORS = ["#b40426", "#3b4cc0", "#bdbbbb"] # positive, negative, not significant

CLASSES = ['positive', 'negative', 'not significant']

#################################################################################
# 1. COMPUTATION
#################################################################################

def stat_test_props(ep, t_window=T_WINDOW):
    """ windows of the test: [-t_window, 0] vs the last t_window s of the stimulus """
    t0 = max([0, ep.time_duration[0]-t_window])
    return dict(interval_pre=[-t_window, 0],
                interval_post=[t0, t0+t_window],
                test='ttest',
                sign='both')


def check_baseline(ep, t_window=T_WINDOW):
    """ warns if the pre-stimulus window of the episodes is shorter than the baseline window """
    if ep.t[0] > -t_window+1e-3:
        print(' [!!] the episodes start %.1fs before the stimulus: shorter than the %.1fs baseline' %\
                    (-ep.t[0], t_window))
        print('      window of the test --> build the episodes with prestim_duration=%.1f' % PRESTIM)
        print('      (e.g. with Responsiveness_methods.load_episodes) [!!]')


def load_episodes(data, protocol, quantities=['dFoF'], prestim_duration=PRESTIM, verbose=False):
    """
    episodes of "protocol" in "data", whatever the name of the protocol in that file
        (see protocol_names.py), with the same pre-stimulus window in all files
    """
    return EpisodeData(data,
                       protocol_name=protocol_name(data, protocol),
                       prestim_duration=prestim_duration,
                       quantities=quantities,
                       verbose=verbose)


def roi_responsiveness(ep,
                       episode_cond=None,
                       repetition_keys=None,
                       quantity='dFoF',
                       alpha=ALPHA,
                       t_window=T_WINDOW,
                       n_min_episodes=N_MIN_EPISODES):
    """
    test of every ROI, for each stimulus condition

    episode_cond: episodes to consider (e.g. a behavioral state), all by default
    repetition_keys: parameters whose episodes are pooled as repetitions of the same stimulus
        None (default) : all the varied parameters -> one condition (all the episodes)
        ['repeat']     : one condition per stimulus (e.g. per contrast)

    returns a dict:
        'significant', 'value' : arrays (nROIs, nConditions)
        'conditions'           : list (nConditions) of {parameter: value}
        'split_keys'           : the parameters defining the conditions
        conditions with too few episodes (n_min_episodes) are left out (nConditions can be 0)
    """
    if repetition_keys is None:
        repetition_keys = list(ep.varied_parameters.keys())
    check_baseline(ep, t_window)

    resp = np.asarray(getattr(ep, quantity)) # episodes x ROIs x time
    nROIs = resp.shape[1]
    split_keys = [k for k in ep.varied_parameters if k not in repetition_keys]
    if episode_cond is None:
        episode_cond = ep.find_episode_cond()
    episode_cond = np.asarray(episode_cond, dtype=bool)

    # mean of each episode and ROI in the two windows (same windows as stat_test_props)
    #   kept on the episodes object: computed once for all the states / conditions
    props = stat_test_props(ep, t_window)
    cache = ep.__dict__.setdefault('_window_means', {})
    key = (quantity, t_window, resp.shape)
    if key not in cache:
        cache[key] = (resp[:, :, ep.compute_interval_cond(props['interval_pre'])].mean(axis=-1),
                      resp[:, :, ep.compute_interval_cond(props['interval_post'])].mean(axis=-1))
    pre, post = cache[key]

    # conditions: combinations of the values of the split keys (as pre_post_statistics)
    if len(split_keys)>0:
        combos = list(itertools.product(*[ep.varied_parameters[k] for k in split_keys]))
    else:
        combos = [()]

    significant, value, conditions = [], [], []
    for combo in combos:
        cond = episode_cond.copy()
        if len(split_keys)>0:
            cond &= ep.find_episode_cond(key=split_keys, value=list(combo))
        if np.sum(cond) < n_min_episodes:
            continue # not tested
        x, y = pre[cond], post[cond] # episodes x ROIs
        # paired t-test for all the ROIs at once (= stat_tools.StatTest(x, y, test='ttest'))
        with np.errstate(invalid='ignore', divide='ignore'):
            pval = stats.ttest_rel(x, y, axis=0).pvalue
        significant.append(np.nan_to_num(pval, nan=1.) < alpha) # failed test: not significant
        value.append(np.mean(y-x, axis=0))
        conditions.append(dict(zip(split_keys, combo)))

    significant = np.array(significant, dtype=bool).T.reshape(nROIs, -1)
    value = np.array(value, dtype=float).T.reshape(nROIs, -1)
    return dict(significant=significant, value=value,
                conditions=conditions, split_keys=split_keys)


def classify(significant, value):
    """ -> positive, negative, not significant (boolean arrays) """
    significant = np.asarray(significant, dtype=bool)
    value = np.asarray(value, dtype=float)
    return significant & (value > 0), significant & (value < 0), ~significant


def behavioral_states(ep, behavior_split=False, running_threshold=RUNNING_THRESHOLD):
    """ {state: episode condition}: {'all': None} or {'ACT': running, 'REST': not running} """
    if not behavior_split:
        return {'all': None}
    running = np.asarray(compute_high_arousal_cond(ep,
                                                   running_speed_threshold=running_threshold,
                                                   metric="locomotion"), dtype=bool)
    return {'ACT': running, 'REST': ~running}


def session_responsiveness(data, protocol,
                           behavior_split=False,
                           subprotocol_split=False,
                           quantity='dFoF',
                           **test_args):
    """
    responsiveness of all the ROIs of one session

    subprotocol_split: one condition per stimulus (otherwise all the episodes pooled)
    behavior_split: ACT (running during the stimulus) and REST episodes separately

    returns {state: roi_responsiveness output}, state in 'all' or 'ACT', 'REST'
    """
    quantities = [quantity]+(['running'] if behavior_split else [])
    ep = load_episodes(data, protocol, quantities=quantities)
    repetition_keys = ['repeat'] if subprotocol_split else None
    return {state: roi_responsiveness(ep, episode_cond=cond,
                                      repetition_keys=repetition_keys,
                                      quantity=quantity, **test_args)
            for state, cond in behavioral_states(ep, behavior_split).items()}


def condition_label(condition):
    """ {'contrast':0.5} -> 'contrast=0.5' """
    return ', '.join('%s=%s' % (k, ('%g' % v) if isinstance(v, (float, np.floating)) else v)
                     for k, v in condition.items())


def pool_sessions(results, by_average='session', subset_rois=None):
    """
    responsive fractions over sessions, per condition

    results: roi_responsiveness outputs, one per session
    by_average: 'ROI' (all ROIs pooled) or 'session' (mean +/- SEM of the session fractions)
    subset_rois: None or one list of ROI indices per session (fractions within the subset)

    returns a list (one per condition, sorted by parameter values) of dicts:
        'condition', 'label', 'pos', 'neg', 'ns' (fractions), 'pos_sem', 'neg_sem'
        (nan for 'ROI'), 'n_sessions', 'n_rois'
        only the sessions where the condition could be tested contribute
    """
    by_average = {'ROIs':'ROI', 'means':'session'}.get(by_average, by_average)
    if by_average not in ['ROI', 'session']:
        raise ValueError('by_average should be "ROI" or "session", got "%s"' % by_average)

    # conditions of all sessions, matched by their parameter values
    conditions = {}
    for r in results:
        for c in r['conditions']:
            conditions.setdefault(condition_label(c), c)
    labels = sorted(conditions, key=lambda l: tuple(conditions[l].values()))

    pooled = []
    for label in labels:
        pos_s, neg_s = [], []
        for s, r in enumerate(results):
            col = [i for i, c in enumerate(r['conditions']) if condition_label(c)==label]
            if len(col)==0:
                continue # condition not tested in that session
            pos, neg, _ = classify(r['significant'][:, col[0]], r['value'][:, col[0]])
            if subset_rois is not None:
                pos, neg = pos[subset_rois[s]], neg[subset_rois[s]]
            if len(pos)>0:
                pos_s.append(pos)
                neg_s.append(neg)

        entry = dict(condition=conditions[label], label=label,
                     n_sessions=len(pos_s), n_rois=int(np.sum([len(p) for p in pos_s])))
        if len(pos_s)==0:
            entry.update(pos=np.nan, neg=np.nan, ns=np.nan, pos_sem=np.nan, neg_sem=np.nan)
        elif by_average=='ROI':
            entry.update(pos=np.mean(np.concatenate(pos_s)), neg=np.mean(np.concatenate(neg_s)),
                         pos_sem=np.nan, neg_sem=np.nan)
        else:
            pos_f = [np.mean(p) for p in pos_s]
            neg_f = [np.mean(n) for n in neg_s]
            entry.update(pos=np.mean(pos_f), neg=np.mean(neg_f),
                         pos_sem=stats.sem(pos_f) if len(pos_f)>1 else np.nan,
                         neg_sem=stats.sem(neg_f) if len(neg_f)>1 else np.nan)
        if len(pos_s)>0:
            entry['ns'] = 1-entry['pos']-entry['neg']
        pooled.append(entry)

    return pooled


def responsiveness_per_protocol(data_s, protocols,
                                by_average='ROI',
                                behavior_split=False,
                                subprotocol_split=False,
                                quantity='dFoF',
                                verbose=True):
    """
    the numbers of `plot_responsiveness_per_protocol`

    returns a list of panels (dicts): 'protocol', 'state', and the keys of `pool_sessions`
        order: protocol -> condition -> state
    """
    panels = []
    for p in protocols:
        results = []
        for data in data_s:
            try:
                results.append(session_responsiveness(data, p,
                                                      behavior_split=behavior_split,
                                                      subprotocol_split=subprotocol_split,
                                                      quantity=quantity))
            except ValueError as e:
                print(' [!!] %s: session skipped (%s)' % (p, str(e)[:120]))
        if len(results)==0:
            continue
        states = list(results[0].keys())
        pooled = {state: pool_sessions([r[state] for r in results], by_average=by_average)
                  for state in states}
        labels = []
        for state in states:
            labels += [c['label'] for c in pooled[state] if c['label'] not in labels]
        for label in labels:
            for state in states:
                match = [c for c in pooled[state] if c['label']==label]
                if len(match)>0:
                    panels.append(dict(protocol=p, state=state, **match[0]))
                else: # not tested in that state (too few episodes in all sessions)
                    panels.append(dict(protocol=p, state=state, label=label, n_sessions=0,
                                       n_rois=0, pos=np.nan, neg=np.nan, ns=np.nan,
                                       pos_sem=np.nan, neg_sem=np.nan))
        if verbose:
            for panel in [q for q in panels if q['protocol']==p]:
                print('%s %s %s: pos=%.1f%%, neg=%.1f%% (%i ROIs, %i sessions)' %\
                      (short_name(p), panel['label'], panel['state'] if behavior_split else '',
                       100*panel['pos'], 100*panel['neg'], panel['n_rois'], panel['n_sessions']))
    return panels


def classified_traces(data_s, protocol, quantity='dFoF', **test_args):
    """
    trial-averaged trace of every ROI (all the episodes of the protocol pooled, baseline
        [-T_WINDOW, 0] subtracted) and its responsiveness class, for each session

    returns dict:
        't', 'duration'
        'sessions': list (one per session) of dicts:
            'class' : array of class names (one per ROI), "not tested" if too few episodes
            'traces': array (nROIs, time)
    """
    sessions = []
    for data in data_s:
        try:
            ep = load_episodes(data, protocol, quantities=[quantity])
        except ValueError as e:
            print(' [!!] %s: session skipped (%s)' % (protocol, str(e)[:120]))
            continue
        r = roi_responsiveness(ep, quantity=quantity, **test_args)
        resp = np.asarray(getattr(ep, quantity))
        traces = np.nanmean(resp, axis=0)
        traces = traces - np.nanmean(traces[:, (ep.t>=-T_WINDOW) & (ep.t<0)],
                                     axis=1, keepdims=True)
        if r['significant'].shape[1]==0:
            classes = np.array(['not tested']*resp.shape[1])
        else:
            pos, neg, _ = classify(r['significant'][:, 0], r['value'][:, 0])
            classes = np.where(pos, 'positive', np.where(neg, 'negative', 'not significant'))
        sessions.append(dict(**{'class': classes}, traces=traces))
        t, duration = ep.t, ep.time_duration[0]
    if len(sessions)==0:
        raise ValueError('protocol "%s" found in none of the sessions' % protocol)
    return dict(t=t, duration=duration, sessions=sessions)


def negative_fraction_per_session(data_s, protocol, quantity='dFoF', classified=None):
    """
    fraction of the responsive ROIs that are negatively responsive, per session:
        n_negative / (n_positive + n_negative)
        NaN for the sessions without any responsive ROI

    returns fractions (array, one per session), n_positive, n_negative (arrays)
    """
    if classified is None:
        classified = classified_traces(data_s, protocol, quantity=quantity)
    n_pos = np.array([np.sum(s['class']=='positive') for s in classified['sessions']])
    n_neg = np.array([np.sum(s['class']=='negative') for s in classified['sessions']])
    with np.errstate(invalid='ignore', divide='ignore'):
        fractions = np.where(n_pos+n_neg>0, n_neg/(n_pos+n_neg), np.nan)
    return fractions, n_pos, n_neg


# TIMING OF THE RESPONSE: ON / sustained / OFF ##################################
#   positive / negative / not significant: the test above, on the dF/F (unchanged)
#   timing: increase of the deconvolved activity (no slow decay of the indicator) in 3 windows,
#           each one compared to the baseline [-T_WINDOW, 0] (paired t-test over the episodes,
#           alpha/3: Bonferroni over the 3 windows)
#       ON        [0, ON_WINDOW]                                   (after the onset)
#       SUSTAINED [max(ON_WINDOW, duration-T_WINDOW), duration]    (end of the stimulus)
#       OFF       [duration, duration+OFF_WINDOW]                  (after the offset)
#                 also above the last END_WINDOW s of the stimulus: an ON response still
#                 decaying after a short stimulus is not counted as OFF
#   class of each ROI (one per ROI, the priority is the order below):
#       negative        : negative on the dF/F (OASIS is non-negative: a suppression is only a
#                         decrease of the baseline activity, unreliable for quiet cells)
#       sustained       : increase in SUSTAINED (whatever ON and OFF)
#       ON-OFF          : increase in ON and OFF, not in SUSTAINED
#       ON              : increase in ON only
#       OFF             : increase in OFF only
#       positive (other): positive on the dF/F, no window significant in the deconvolved
#       not significant : the rest
#   -> transient ON / OFF cells, not significant in the dF/F test (which uses the end of the
#      stimulus), are counted: the positive classes add up to more than the "positive" fraction
ON_WINDOW = 1.          # s, after the stimulus onset
OFF_WINDOW = 1.         # s, after the stimulus offset (the episodes extend PRESTIM after it)
MIN_SUSTAINED = 0.5     # s, shortest sustained window (shorter stimuli: no sustained class)
END_WINDOW = 0.5        # s, end of the stimulus, compared to the OFF window
TAU = 1.3               # s, indicator decay for the deconvolution (same as timecourse_methods)
TIMING_CLASSES = ['ON', 'sustained', 'OFF', 'ON-OFF', 'positive (other)',
                  'negative', 'not significant']
TIMING_COLORS = {'ON': '#f4a261', 'sustained': '#c51b7d', 'OFF': '#e9c46a',
                 'ON-OFF': '#7b2d26', 'positive (other)': '#f2c4c4',
                 'negative': '#3b4cc0', 'not significant': '#bdbbbb'}


def timing_windows(duration, on_window=ON_WINDOW, off_window=OFF_WINDOW, t_window=T_WINDOW):
    """ {'ON': [t0, t1], 'SUSTAINED': [t0, t1] or None (stimulus too short), 'OFF': [t0, t1]} """
    on = [0., min(on_window, duration)]
    t0 = max(on_window, duration-t_window)
    sustained = [t0, duration] if duration-t0>=MIN_SUSTAINED else None
    return {'ON': on, 'SUSTAINED': sustained, 'OFF': [duration, duration+off_window]}


def roi_timing(ep, quantity='Deconvolved', episode_cond=None, alpha=ALPHA,
               t_window=T_WINDOW, on_window=ON_WINDOW, off_window=OFF_WINDOW):
    """
    increase of every ROI in the ON / SUSTAINED / OFF windows vs the baseline [-t_window, 0]
        (all the episodes of episode_cond pooled, paired t-test, alpha/number of windows)

    returns dict: 'ON', 'SUSTAINED', 'OFF' -> boolean arrays (nROIs), all False for a window
                  that could not be tested (stimulus too short, episodes too short)
                  'windows': the windows used
    """
    resp = np.asarray(getattr(ep, quantity)) # episodes x ROIs x time
    if episode_cond is not None:
        resp = resp[np.asarray(episode_cond, dtype=bool)]
    windows = timing_windows(ep.time_duration[0], on_window, off_window, t_window)
    if windows['OFF'][1] > ep.t[-1]+1e-3:
        print(' [!!] the episodes end %.1fs after the stimulus: no OFF window of %.1fs' %\
              (ep.t[-1]-ep.time_duration[0], off_window))
        windows['OFF'] = None
    tested = [w for w in windows if windows[w] is not None]
    mean_in = lambda interval: resp[:, :, (ep.t>=interval[0]) & (ep.t<=interval[1])].mean(axis=-1)

    def increase(x, y):
        """ y > x, paired t-test over the episodes, alpha/number of windows """
        with np.errstate(invalid='ignore', divide='ignore'):
            pval = stats.ttest_rel(x, y, axis=0).pvalue
        return (np.nan_to_num(pval, nan=1.) < alpha/len(tested)) & (np.mean(y-x, axis=0)>0)

    pre = resp[:, :, (ep.t>=-t_window) & (ep.t<0)].mean(axis=-1)
    out = dict(windows=windows)
    for w, interval in windows.items():
        out[w] = np.zeros(resp.shape[1], dtype=bool)
        if interval is None or len(resp)<N_MIN_EPISODES:
            continue
        post = mean_in(interval)
        out[w] = increase(pre, post)
        if w=='OFF': # also above the end of the stimulus: not the decay of an ON response
            duration = ep.time_duration[0]
            out[w] &= increase(mean_in([max(0, duration-END_WINDOW), duration]), post)
    return out


def timing_classes(timing, positive, negative):
    """ class of each ROI (see TIMING_CLASSES) from roi_timing and the dF/F test """
    on, sus, off = timing['ON'], timing['SUSTAINED'], timing['OFF']
    classes = np.full(len(on), 'not significant', dtype=object)
    classes[positive] = 'positive (other)'
    classes[off & ~on & ~sus] = 'OFF'
    classes[on & ~off & ~sus] = 'ON'
    classes[on & off & ~sus] = 'ON-OFF'
    classes[sus] = 'sustained'
    classes[negative] = 'negative'
    return classes


def session_timing(data, protocol, subprotocol_split=False,
                   timing_quantity='Deconvolved', quantity='dFoF', **timing_args):
    """
    timing class of every ROI of one session
        the deconvolved traces are built from the dF/F if not there yet (OASIS, Tau=TAU)

    subprotocol_split: False -> all the episodes of the protocol pooled (one condition)
                       True  -> one condition per stimulus (both tests on its episodes only)
    returns dict: 'conditions': list of {'condition', 'label', 'class' (array of
                  TIMING_CLASSES, one per ROI)}, 'windows'
        conditions with too few episodes (N_MIN_EPISODES) are left out
    """
    if timing_quantity=='Deconvolved' and not hasattr(data, 'Deconvolved'):
        data.build_Deconvolved(Tau=TAU, quantity='dFoF')
    ep = load_episodes(data, protocol, quantities=list(dict.fromkeys([quantity, timing_quantity])))
    r = roi_responsiveness(ep, quantity=quantity,
                           repetition_keys=['repeat'] if subprotocol_split else None)
    if r['significant'].shape[1]==0:
        raise ValueError('too few episodes')
    conditions, windows = [], None
    for j, c in enumerate(r['conditions']):
        cond = ep.find_episode_cond(key=list(c), value=list(c.values())) if len(c) else None
        pos, neg, _ = classify(r['significant'][:, j], r['value'][:, j])
        timing = roi_timing(ep, quantity=timing_quantity, episode_cond=cond, **timing_args)
        windows = timing['windows']
        conditions.append({'condition': c, 'label': condition_label(c),
                           'class': timing_classes(timing, pos, neg)})
    return {'conditions': conditions, 'windows': windows}


def _timing_fractions(class_s, by_average):
    """ fractions (and SEM across sessions) of the timing classes, class_s: one array per session """
    if by_average=='ROI':
        classes = np.concatenate(class_s)
        return {c: np.mean(classes==c) for c in TIMING_CLASSES}, \
               {c: np.nan for c in TIMING_CLASSES}
    per_session = {c: [np.mean(s==c) for s in class_s if len(s)] for c in TIMING_CLASSES}
    return {c: np.mean(f) for c, f in per_session.items()}, \
           {c: stats.sem(f) if len(f)>1 else np.nan for c, f in per_session.items()}


def timing_per_protocol(data_s, protocols, by_average='ROI', subprotocol_split=False,
                        verbose=True, **timing_args):
    """
    fraction of each timing class, per protocol (and per stimulus if subprotocol_split)

    by_average: 'ROI' (all ROIs pooled) or 'session' (mean +/- SEM of the session fractions)
    returns a list of panels (dicts): 'protocol', 'label' ('' if not split), 'fractions'
        {class: f}, 'sems' {class: sem}, 'n_rois', 'n_sessions', 'windows' (first session)
        only the sessions where the condition could be tested contribute
    """
    by_average = {'ROIs':'ROI', 'means':'session'}.get(by_average, by_average)
    panels = []
    for p in protocols:
        sessions = []
        for data in data_s:
            try:
                sessions.append(session_timing(data, p, subprotocol_split=subprotocol_split,
                                               **timing_args))
            except ValueError as e:
                print(' [!!] %s: session skipped (%s)' % (p, str(e)[:120]))
        if len(sessions)==0:
            continue
        conditions = {}  # matched by label across sessions, sorted by parameter values
        for s in sessions:
            for c in s['conditions']:
                conditions.setdefault(c['label'], c['condition'])
        for label in sorted(conditions, key=lambda l: tuple(conditions[l].values())):
            class_s = [c['class'] for s in sessions for c in s['conditions'] if c['label']==label]
            fractions, sems = _timing_fractions(class_s, by_average)
            panel = dict(protocol=p, label=label, condition=conditions[label],
                         fractions=fractions, sems=sems, windows=sessions[0]['windows'],
                         n_rois=int(sum(len(c) for c in class_s)), n_sessions=len(class_s))
            panels.append(panel)
            if verbose:
                print('%s %s (%i ROIs, %i sessions): ' % (short_name(p), label, panel['n_rois'],
                                                          panel['n_sessions']) +
                      ', '.join('%s=%.1f%%' % (c, 100*f) for c, f in fractions.items()))
    return panels


#################################################################################
# 2. PLOTS
#################################################################################

def plot_traces_by_responsiveness(data_s, protocol,
                                  quantity='dFoF',
                                  with_individual=False,
                                  classified=None,
                                  colors=COLORS):
    """
    average trace (+/- SEM across ROIs, all sessions pooled) of the positive, negative and
        not significant ROIs, and of all the ROIs
        with_individual: also the individual ROI traces (thin lines, y-axis kept on the average)

    for one session: plot_traces_by_responsiveness([data], protocol)
    classified: output of classified_traces (not recomputed)

    returns fig, AX
    """
    if classified is None:
        classified = classified_traces(data_s, protocol, quantity=quantity)
    t, duration = classified['t'], classified['duration']
    classes = np.concatenate([s['class'] for s in classified['sessions']])
    traces = np.concatenate([s['traces'] for s in classified['sessions']])
    n_sessions = len(classified['sessions'])

    fig, AX = pt.figure(axes=(4, 1), ax_scale=(1.2, 1.2), wspace=1.5, top=2)
    groups = [(c, classes==c, color) for c, color in zip(CLASSES, colors)]
    groups.append(('all ROIs', np.isin(classes, CLASSES), 'k'))
    for ax, (name, cond, color) in zip(AX, groups):
        X = traces[cond]
        ax.axvspan(0, duration, color='grey', alpha=0.15, lw=0)
        ax.axhline(0, color='k', lw=0.3)
        if len(X)>0:
            mean = np.nanmean(X, axis=0)
            sem = stats.sem(X, axis=0, nan_policy='omit') if len(X)>1 else np.zeros_like(mean)
            if with_individual and name!='all ROIs':
                ax.plot(t, X.T, color=color, lw=0.2, alpha=0.15)
            ax.fill_between(t, mean-sem, mean+sem, color=color, alpha=0.3, lw=0)
            ax.plot(t, mean, color='k' if with_individual else color, lw=1.2)
            # y-axis on the average (+/- SEM), not on the individual traces
            low, high = np.nanmin(mean-sem), np.nanmax(mean+sem)
            margin = 0.15*max(high-low, 1e-3)
            ax.set_ylim(low-margin, high+margin)
        pt.set_plot(ax, xlabel='time (s)', ylabel='$\\Delta$F/F' if ax is AX[0] else '')
        ax.set_title('%s\n%i ROIs (%.0f%%)' % (name, len(X), 100*len(X)/max(1, np.sum(groups[3][1]))),
                     fontsize=7)
    fig.suptitle('%s -- %i session%s' % (short_name(protocol), n_sessions,
                                          's' if n_sessions>1 else ''), fontsize=8)
    return fig, AX


def plot_negative_fraction(data_s, protocols, quantity='dFoF', ax=None, color='k'):
    """
    fraction of the responsive ROIs that are negative (n_neg / (n_pos + n_neg)),
        one point per session and mean +/- SEM, for each protocol
        sessions without any responsive ROI are left out (number given below)

    returns fig, ax, results ({protocol: (fractions, n_positive, n_negative)})
    """
    if ax is None:
        fig, ax = pt.figure(ax_scale=(0.5*len(protocols)+0.3, 1.2), bottom=2.2, top=1.2)
    else:
        fig = ax.figure
    results, labels = {}, []
    for i, p in enumerate(protocols):
        fractions, n_pos, n_neg = negative_fraction_per_session(data_s, p, quantity=quantity)
        results[p] = (fractions, n_pos, n_neg)
        valid = np.isfinite(fractions)
        x = i + 0.15*np.linspace(-1, 1, max(1, np.sum(valid)))
        ax.plot(x, fractions[valid], 'o', ms=3, color=color, alpha=0.5)
        if np.sum(valid)>0:
            mean = np.mean(fractions[valid])
            sem = stats.sem(fractions[valid]) if np.sum(valid)>1 else 0
            ax.errorbar(i+0.3, mean, yerr=sem, fmt='s', ms=4, color=color, capsize=2)
        labels.append('%s\nn=%i%s' % (short_name(p).replace('Natural-Images-4-repeats',
                                                              'natural-images'),
                                      np.sum(valid),
                                      ' (%i excl.)' % np.sum(~valid) if np.sum(~valid)>0 else ''))
        print('%s: negative fraction = %.2f +/- %.2f (%i sessions, %i without responsive ROI)' %\
              (short_name(p), np.nanmean(fractions),
               stats.sem(fractions[valid]) if np.sum(valid)>1 else np.nan,
               np.sum(valid), np.sum(~valid)))
    ax.axhline(0.5, color='grey', lw=0.5, ls='--')
    pt.set_plot(ax, ylabel='negative / responsive\nROIs', ylim=[0, 1],
                yticks=[0, 0.5, 1], xticks=np.arange(len(protocols)),
                xticks_labels=labels, xticks_rotation=60)
    return fig, ax, results


def plot_pie(ax, pos, neg, ns, title='', pos_sem=np.nan, neg_sem=np.nan,
             colors=COLORS, fontsize=6):
    """ pie chart positive / negative / not significant, with the percentages below """
    if not np.isfinite(pos):
        ax.axis('off')
        pt.annotate(ax, 'not enough\nepisodes', (0.5, 0.5), ha='center', va='center',
                    fontsize=fontsize)
        ax.set_title(title, fontsize=fontsize+1)
        return
    pt.pie(data=[pos, neg, ns], ax=ax, COLORS=colors)
    ax.set_title(title, fontsize=fontsize+1)
    for i, (name, value, sem) in enumerate([('Pos', pos, pos_sem), ('Neg', neg, neg_sem)]):
        text = '%s= %.1f' % (name, 100*value) + (' ± %.1f' % (100*sem) if np.isfinite(sem) else '')
        pt.annotate(ax, text+' %', (1, -0.2*i), ha='right', va='top', fontsize=fontsize)


def averaging_note(ax, by_average, n):
    """ how the fractions were averaged, below the first panel """
    text = 'average over %i ROIs' % n if by_average=='ROI' else\
           'average over %i sessions\nmean$\\pm$SEM across sessions' % n
    pt.annotate(ax, text, (0, -0.6), ha='left', va='top', fontsize=8)


def plot_responsiveness_per_protocol(data_s,
                                     protocols=None,
                                     by_average='ROI',
                                     behavior_split=False,
                                     subprotocol_split=False,
                                     colors=COLORS,
                                     quantity='dFoF',
                                     type=None):
    '''
    pie charts of responsiveness (positive, negative, not significant) for each protocol,
        optionally per stimulus condition (subprotocol_split) and per behavioral state (behavior_split)

    :param data_s: list of Data (with dFoF built)
    :param protocols: protocol names (any name of protocol_names.py), all those of the first file by default
    :param by_average: 'ROI' (all ROIs pooled) or 'session' (mean +/- SEM across sessions)
    :param behavior_split: ACT (running) / REST episodes separately
    :param subprotocol_split: one pie per stimulus condition
    :param colors: [positive, negative, not significant]
    :param type: former name of by_average ('means' -> 'session', 'ROI')

    returns fig, AX
    '''
    if type is not None:
        by_average = 'session' if type=='means' else type
    by_average = {'ROIs':'ROI', 'means':'session'}.get(by_average, by_average)
    if protocols is None or list(protocols)==['']:
        protocols = [str(p) for p in data_s[0].protocols]

    panels = responsiveness_per_protocol(data_s, protocols, by_average=by_average,
                                         behavior_split=behavior_split,
                                         subprotocol_split=subprotocol_split,
                                         quantity=quantity)

    title_lines = 1 + int(subprotocol_split) + int(behavior_split)
    fig, AX = pt.figure(axes=(max(1, len(panels)), 1), top=1.+0.5*title_lines)
    AX = np.atleast_1d(AX).flatten()
    for ax, panel in zip(AX, panels):
        title = short_name(panel['protocol'])
        if subprotocol_split and panel['label']:
            title += '\n'+panel['label']
        if behavior_split:
            title += '\n'+panel['state']
        plot_pie(ax, panel['pos'], panel['neg'], panel['ns'], title=title,
                 pos_sem=panel['pos_sem'], neg_sem=panel['neg_sem'], colors=colors)
    if len(panels)>0:
        averaging_note(AX[0], by_average,
                       max(q['n_rois'] for q in panels) if by_average=='ROI' else len(data_s))
    return fig, AX


TIMING_LINE = 0.16     # spacing of the text lines below the pie (axes fraction)


def plot_timing_pie(ax, fractions, title='', sems=None, windows=None, fontsize=6):
    """
    one-ring pie of the timing classes (TIMING_CLASSES), listed below (color square + %)
        windows: used to write "not tested" for a class whose window could not be tested
        (the windows themselves are in the panels returned by timing_per_protocol)
    returns the number of text lines below the pie
    """
    sems = sems or {}
    untested = {'sustained': 'SUSTAINED', 'OFF': 'OFF'}
    classes = [c for c in TIMING_CLASSES if fractions.get(c, 0)>0]
    pt.pie(data=[fractions[c] for c in classes], ax=ax,
           COLORS=[TIMING_COLORS[c] for c in classes])
    ax.set_title(title, fontsize=fontsize+1)
    lines = []
    for c in TIMING_CLASSES:
        if windows is not None and c in untested and windows.get(untested[c]) is None:
            lines.append((c, '%s: not tested' % c))
        else:
            sem = sems.get(c, np.nan)
            lines.append((c, '%s %.1f' % (c, 100*fractions[c]) +
                          (' ± %.1f' % (100*sem) if np.isfinite(sem) else '') + ' %'))
    for i, (c, text) in enumerate(lines):
        y = -0.05-TIMING_LINE*i
        ax.text(0., y, '■', color=TIMING_COLORS[c], transform=ax.transAxes,
                ha='left', va='top', fontsize=fontsize+1)
        ax.text(0.12, y, text, color='k', transform=ax.transAxes,
                ha='left', va='top', fontsize=fontsize)
    return len(lines)


def plot_timing_per_protocol(data_s, protocols, by_average='ROI', subprotocol_split=False,
                             **timing_args):
    """
    one-ring pie per protocol: ON, sustained, OFF, ON-OFF, positive (other), negative,
        not significant (see timing_per_protocol and the TIMING section above)

    subprotocol_split: False (default) -> one pie per protocol, all its episodes pooled
                       True            -> one pie per stimulus of each protocol (more detail,
                                          fewer episodes per test)
    returns fig, AX, panels
    """
    panels = timing_per_protocol(data_s, protocols, by_average=by_average,
                                 subprotocol_split=subprotocol_split, **timing_args)
    fig, AX = pt.figure(axes=(max(1, len(panels)), 1), top=1.+0.5*subprotocol_split,
                        bottom=7., wspace=2.5)
    AX = np.atleast_1d(AX).flatten()
    n_lines = 0
    for ax, panel in zip(AX, panels):
        title = short_name(panel['protocol'])
        if subprotocol_split and panel['label']:
            title += '\n'+panel['label']
        n_lines = plot_timing_pie(ax, panel['fractions'], sems=panel['sems'],
                                  windows=panel['windows'], title=title)
    if len(panels)>0:
        note = 'average over %i ROIs' % max(q['n_rois'] for q in panels) if by_average=='ROI' else\
               'average over %i sessions, mean$\\pm$SEM across sessions' % len(data_s)
        AX[0].text(0., -0.1-TIMING_LINE*n_lines, note, transform=AX[0].transAxes,
                   ha='left', va='top', fontsize=6)
    return fig, AX, panels


def roi_colors(significant, value):
    """ bar colors: significant positive/negative: green/red, not significant: lime/pink """
    return [('green' if v>=0 else 'red') if s else ('lime' if v>=0 else 'pink')
            for s, v in zip(significant, value)]


def plot_session_bars(ax, significant, value, title=''):
    """ response value of each ROI (bars) and pie of the responsive fractions (inset) """
    ax.bar(np.arange(len(value)), value, color=roi_colors(significant, value))
    ax.set_xlabel('ROI #')
    ax.set_ylabel('Responsiveness')
    ax.set_title(title)
    pos, neg, ns = classify(significant, value)
    if len(value)>0:
        # top right corner of the panel (axes coordinates: x, y, width, height)
        inset = ax.inset_axes([0.72, 0.68, 0.3, 0.3])
        inset.pie([np.sum(pos), np.sum(neg), np.sum(ns)], colors=['g', 'r', 'gray'])
        inset.set_aspect('equal')


def load_session(SESSIONS, index, dFoF_options=None):
    data = Data(SESSIONS['files'][index], verbose=False)
    data.build_dFoF(**(dFoF_options or {}), verbose=False)
    return data


def study_responsiveness(SESSIONS, protocol, index=None, dFoF_options=None, ncols=5):
    """
    responsiveness of each ROI, one panel per session (all the episodes of the protocol pooled):
        bar plot of the response values, pie of the responsive fractions (top right)

    index: None (all the sessions of SESSIONS), a session index, or a list of indices
    dFoF_options: arguments of data.build_dFoF (use the same as in the rest of the analysis)

    returns fig, AX (one axis per session)
    """
    if isinstance(protocol, (int, np.integer)) and isinstance(index, str):
        protocol, index = index, protocol # former order: (SESSIONS, index, protocol)
    if index is None:
        indices = list(range(len(SESSIONS['files'])))
    else:
        indices = list(np.atleast_1d(index))

    ncols = min(ncols, len(indices))
    nrows = int(np.ceil(len(indices)/ncols))
    single = len(indices)==1
    fig, AX = plt.subplots(nrows, ncols, squeeze=False,
                           figsize=(4, 3) if single else (1.8*ncols, 1.8*nrows))
    AX = AX.flatten()
    for ax, i in zip(AX, indices):
        data = load_session(SESSIONS, i, dFoF_options)
        r = roi_responsiveness(load_episodes(data, protocol))
        sig, val = r['significant'][:, 0], r['value'][:, 0]
        plot_session_bars(ax, sig, val, title='Session #%i' % i)
        print('session #%i: %i significant ROIs out of %i: %s' %\
                (i, np.sum(sig), len(sig), np.flatnonzero(sig).tolist()))
    for ax in AX[len(indices):]:
        fig.delaxes(ax)
    fig.suptitle(short_name(protocol))
    fig.tight_layout()
    return fig, AX[:len(indices)]


def plot_resp_vs_param(data_s,
                       p,
                       AX,
                       test="angle",
                       repetition_keys=['repeat'],
                       means='session',
                       param=None,
                       values=None,
                       param_type=None,
                       subset_rois=None):
    """
    % of positive / negative / not significant ROIs as a function of the parameter "test"

    repetition_keys, param, param_type, subset_rois: see get_vals_resp_vs_param
    values: (pos, neg, ns) already computed with get_vals_resp_vs_param (then x = the values
            of "test" in the first file)
    """
    if values is None:
        pos, neg, ns, conditions = get_vals_resp_vs_param(data_s, p,
                                                          repetition_keys=repetition_keys,
                                                          means=means,
                                                          param=param,
                                                          param_type=param_type,
                                                          subset_rois=subset_rois,
                                                          return_conditions=True)
        x = np.array([c[test] for c in conditions], dtype=float)
    else:
        pos, neg, ns = values[0], values[1], values[2]
        x = np.asarray(load_episodes(data_s[0], p).varied_parameters[test], dtype=float)

    for vals, color in zip([pos, neg, ns], COLORS):
        pt.plot(x, vals, ax=AX, color=color)

    pt.set_plot(ax=AX,
                ylabel='Responsiveness (%)',
                yticks=np.arange(0, 101, 10),
                xticks=x,
                xlabel=test,
                xticks_labels=[f"{xi:.2f}" for xi in x],
                xticks_rotation=90,
                fontsize=15,
                ylim=[0, 101])
    return 0


#################################################################################
# 3. FORMER FUNCTIONS (same names and arguments)
#################################################################################

def calc_responsiveness2(ep,
                         nROIs,
                         alpha=ALPHA,
                         t_window=T_WINDOW,
                         repetition_keys=['repeat'],
                         filtering_cond=None,
                         param=None,
                         param_type=None,
                         quantity='dFoF'):
    '''
    responsiveness of each ROI in "ep", for each combination of the parameters not in repetition_keys

        filtering_cond: episodes to consider (all by default)
        param_type, param: only the episodes with param_type==param

    Returns 3 boolean arrays: responsive, positively responsive, negatively responsive
        (nROIs x nConditions), or (nROIs,) when all the varied parameters are repetition keys
    '''
    cond = ep.find_episode_cond() if filtering_cond is None else np.asarray(filtering_cond)
    if param_type is not None:
        cond = cond & ep.find_episode_cond(key=param_type, value=param)

    r = roi_responsiveness(ep, episode_cond=cond, repetition_keys=repetition_keys,
                           quantity=quantity, alpha=alpha, t_window=t_window)
    resp = r['significant']
    pos, neg, _ = classify(resp, r['value'])
    if len(r['split_keys'])==0 and resp.shape[1]==1:
        return resp[:, 0], pos[:, 0], neg[:, 0]
    return resp, pos, neg


def compute_responsiveness(ep, nROIs, alpha=ALPHA, window=T_WINDOW):
    '''
    responsiveness of each ROI in "ep" (all the episodes pooled)

    returns a dictionary: pos_frac, neg_frac, ns_frac, n_pos, n_neg, n_sig, nROIs
    '''
    r = roi_responsiveness(ep, alpha=alpha, t_window=window)
    if r['significant'].shape[1]==0: # too few episodes
        significant, value = np.zeros(nROIs, dtype=bool), np.zeros(nROIs)
    else:
        significant, value = r['significant'][:, 0], r['value'][:, 0]
    pos, neg, ns = classify(significant, value)
    return dict(pos_frac=np.sum(pos)/nROIs,
                neg_frac=np.sum(neg)/nROIs,
                ns_frac=np.sum(ns)/nROIs,
                n_pos=np.sum(pos),
                n_neg=np.sum(neg),
                n_sig=np.sum(significant),
                nROIs=nROIs)


def plot_protocol_responsiveness(ep, nROIs, AX, protocol="", idx=None,
                                 colors=['red', 'blue', 'grey']):
    '''
    pie chart of the responsiveness in "ep" (one session, all the episodes pooled)
        AX: axis, or array of axes with idx the panel to use
    '''
    ax = AX[idx] if idx is not None else AX
    resp = compute_responsiveness(ep, nROIs)
    print(f"Protocol {protocol} : {resp['n_sig']} significant ROI "
          f"({resp['n_pos']} positive, {resp['n_neg']} negative) out of {nROIs} ROIs")

    pt.pie(data=[resp['pos_frac'], resp['neg_frac'], resp['ns_frac']],
           ax=ax, COLORS=colors, pie_text_settings={'color':'k'})

    title = short_name(protocol)
    title = title.replace('Natural-Images-4-repeats', 'natural-images')
    title = title.replace('ff-gratings-2orientations-8contrasts-15repeats', '2orientations-8contrasts')
    title = title.replace('ff-gratings-8orientation-2contrasts-15repeats',  '8orientations-2contrasts')
    ax.set_title(title)
    pt.annotate(ax, f"+ resp={100*resp['pos_frac']:.1f}%", (1, 0), ha='right', va='top')
    pt.annotate(ax, f"- resp={100*resp['neg_frac']:.1f}%", (1, -0.2), ha='right', va='top')
    pt.annotate(ax, f"{resp['nROIs']} ROIs", (1, -0.4), ha='right', va='top')
    return 0


def _pooled_protocol(data_s, p, t_window, alpha, by_average):
    """ all the episodes pooled, all the sessions -> pool_sessions output (one condition) """
    results = [roi_responsiveness(load_episodes(data, p), alpha=alpha, t_window=t_window)
               for data in data_s]
    pooled = pool_sessions(results, by_average=by_average)
    return pooled[0] if len(pooled)>0 else dict(pos=np.nan, neg=np.nan, ns=np.nan,
                                               pos_sem=np.nan, neg_sem=np.nan, n_rois=0)


def plot_responsiveness2_per_protocol(data_s, AX, idx, p, t_window=T_WINDOW, alpha=ALPHA,
                                      type='means', colors=['red', 'blue', 'grey']):
    """ pie chart of protocol "p" over all the sessions, in AX[idx] (type: 'means' or 'ROI') """
    by_average = 'session' if type=='means' else 'ROI'
    c = _pooled_protocol(data_s, p, t_window, alpha, by_average)
    plot_pie(AX[idx], c['pos'], c['neg'], c['ns'], title=short_name(p),
             pos_sem=c['pos_sem'], neg_sem=c['neg_sem'], colors=colors)
    averaging_note(AX[0], by_average, c['n_rois'] if by_average=='ROI' else len(data_s))
    return 0


def plot_responsiveness2_of_protocol(data_s, AX, idx, p, t_window=T_WINDOW, alpha=ALPHA,
                                     type='means', colors=['red', 'blue', 'grey']):
    """ same as plot_responsiveness2_per_protocol, in the single axis AX (idx not used) """
    by_average = 'session' if type=='means' else 'ROI'
    c = _pooled_protocol(data_s, p, t_window, alpha, by_average)
    plot_pie(AX, c['pos'], c['neg'], c['ns'], title=short_name(p),
             pos_sem=c['pos_sem'], neg_sem=c['neg_sem'], colors=colors)
    averaging_note(AX, by_average, c['n_rois'] if by_average=='ROI' else len(data_s))
    return 0


def get_vals_resp_vs_param(data_s, p,
                           repetition_keys=['repeat'],
                           means='ROI',
                           param=None,
                           param_type=None,
                           subset_rois=None,
                           return_conditions=False):
    """
    % of positive, negative and not significant ROIs for each condition
        (combination of the varied parameters not in repetition_keys)

    means: 'ROI' (all ROIs pooled) or 'session' (mean across sessions)
    param_type, param: only the episodes with param_type==param
    subset_rois: None or one list of ROI indices per session (% within that subset)

    returns pos, neg, ns (arrays of %, one value per condition)
            [, conditions (list of {parameter: value}) if return_conditions]
    """
    results = []
    for data in data_s:
        ep = load_episodes(data, p)
        cond = ep.find_episode_cond()
        if param_type is not None and param is not None:
            cond = cond & ep.find_episode_cond(key=param_type, value=param)
        results.append(roi_responsiveness(ep, episode_cond=cond,
                                          repetition_keys=repetition_keys))
    pooled = pool_sessions(results, by_average=means, subset_rois=subset_rois)
    pos = 100*np.array([c['pos'] for c in pooled])
    neg = 100*np.array([c['neg'] for c in pooled])
    ns = 100*np.array([c['ns'] for c in pooled])
    if return_conditions:
        return pos, neg, ns, [c['condition'] for c in pooled]
    return pos, neg, ns


def plot_contrast_responsiveness_(keys,
                                  Responsive,
                                  sign='positive',
                                  colors=None,
                                  with_label=True,
                                  fig_args={'right':25},
                                  angle="0.0",
                                  ylim=[0, 100],
                                  contrasts=[0.05, 0.18571429, 0.32142857, 0.45714286,
                                             0.59285714, 0.72857143, 0.86428571, 1.]):
    """
    % responsive vs contrast (bars, mean +/- SEM across sessions) and the gain
        (% responsive / contrast, violin) for each key of "Responsive"

    Responsive[key][angle]: array (sessions x contrasts) of % responsive
    """
    if colors is None:
        colors = pt.plt.rcParams['axes.prop_cycle'].by_key()['color']
    if isinstance(keys, str):
        keys, colors = [keys], [colors[0]]

    fig, ax = pt.figure(**fig_args)
    inset = pt.inset(ax, [1.7, 0.1, 0.5, 0.8])

    for i, (key, color) in enumerate(zip(keys, colors)):
        R = np.asarray(Responsive[key][angle])
        y = np.mean(R, axis=0)
        pt.bar(y=y, sy=stats.sem(R, axis=0), x=np.arange(len(y))+0.4*i,
               width=0.5/len(keys), color=color, ax=ax)

        # gain: % responsive / contrast, averaged over contrasts, per session
        Gains = [np.mean(np.asarray(r)/np.asarray(contrasts[:len(r)])) for r in R]
        pt.violin(Gains, x=i, color=color, ax=inset)

        if with_label:
            annot = i*'\n'+' %.1f$\\pm$%.1f, ' % (np.mean(Gains), stats.sem(Gains))
            annot += 'N=%02d %s, ' % (len(R), 'sessions')+key
            pt.annotate(inset, annot, (1., 0.9), va='top', color=color)

    pt.set_plot(ax,
                ylabel='%% responsive \n %s' % sign,
                xlabel='\ncontrast',
                xticks=np.arange(len(contrasts)),
                xticks_labels=['%.2f' % c for c in contrasts],
                yticks=np.arange(0, ylim[1], 10),
                xticks_rotation=90,
                ylim=ylim)
    pt.set_plot(inset, ['left'], title='gain', ylabel='%resp. / contrast')
    return fig, ax

# ---------------------------------------------------------------- p-value labels (figures)
def stars(p, ns=''):
    """ '***' p<0.001, '**' p<0.01, '*' p<0.05, otherwise ns ('' or 'n.s.'); '' if p is NaN """
    if p is None or not np.isfinite(p):
        return ''
    return '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ns))


def p_text(p):
    """ 'n.s.' (p>=0.05 or NaN), 'p<0.001' or 'p=0.012' """
    return 'n.s.' if (np.isnan(p) or p >= 0.05) else ('p<0.001' if p < 0.001 else f'p={p:.3f}')
