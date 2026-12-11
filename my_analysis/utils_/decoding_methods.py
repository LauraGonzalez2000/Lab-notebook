"""
Functions shared by the decoding scripts (Decoding/Decoding-Responses.py, Decoding/Decoding-Responses-LSVC.py)

- get_X_y_data          : one session  -> X (trials x ROIs), y (stimulus labels)
- get_X_y_data_sessions : several sessions (ROIs concatenated, "pseudo-population") or one of them
- plots of the responses, accuracy, confusion matrix, histogram of the accuracies
"""
import os
import numpy as np
import pandas as pd

import physion.utils.plot_tools as pt
from physion.analysis.read_NWB import Data
from physion.analysis.episodes.build import EpisodeData
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler

from utils_.General_overview_episodes import compute_high_arousal_cond


def plot_dataset_responses(X, y, nROIs):
    fig, AX = pt.figure(axes=(1, len(np.unique(y))+1), 
                        ax_scale=(4,.6))

    for x in np.array(X):
        AX[0].plot(range(nROIs), x, lw=0.2, color=None)
    pt.annotate(AX[0], 'Full train set', 
                    (0,1), va='top')
    pt.annotate(AX[0], '(%i trials)' % len(X), 
                    (1,1), va='top', ha='right', fontsize='small')

    for id, ax in zip(np.unique(y), AX[1:]):

        means = X[y['Stim-ID']==id].mean(axis=0)
        stds = X[y['Stim-ID']==id].std(axis=0)
        colors = ['red' if val > 0 else 'blue' for val in means]

        ax.bar(range(nROIs), 
            means, 
            yerr = stds, 
            color=colors, 
            width=1, 
            error_kw={'elinewidth':0.2})

        pt.set_plot(ax, 
                    ylabel='$\\Delta$F/F',
                    xlabel='' if ax!=AX[-1] else 'ROIs',
                    xticks_labels=[] if ax!=AX[-1] else None)
        pt.annotate(ax, id[0:10]+id[24:], (0,1), va='top') #for natural images
        pt.annotate(ax, '(%i trials)' % np.sum(y['Stim-ID']==id), 
                    (1,1), va='top', ha='right', fontsize='small')

    pt.set_common_ylims(AX)

    return fig, AX

def plot_train_test_responses(X_train, y_train, X_test, y, nROIs):
    fig, AX = pt.figure(axes=(1, len(np.unique(y))+1), 
                    ax_scale=(4,.6))

    for x in np.array(X_test):
        AX[0].plot(range(nROIs), x, lw=0.1, color=None)
    pt.annotate(AX[0], 'Test set: (%i single trials)' % len(X_test), 
                (0,1), va='top')
    
    for id, ax in zip(np.unique(y), AX[1:]):

        ax.bar(range(nROIs), 
            X_train[y_train['Stim-ID']==id].mean(axis=0), 
            yerr=X_train[y_train['Stim-ID']==id].std(axis=0), 
            color=None)
        pt.annotate(ax, f'Training Set: {id}', (0,1), va='top')
        pt.annotate(ax, '(%i samples)' % np.sum(y_train['Stim-ID']==id), 
                    (1,1), va='top', ha='right', fontsize='small')

    for ax in AX:
        pt.set_plot(ax, 
                    ylabel='$\\Delta$F/F',
                    xlabel='' if ax!=AX[-1] else 'ROIs',
                    xticks_labels=[] if ax!=AX[-1] else None)

def plot_accuracy(score, chance):
    fig, ax = pt.figure(ax_scale=(0.8,1.))
    ax.bar([0], [score], label='single NN-decoder', color='grey')
    ax.plot([-1, 1], [chance, chance], ':', label='chance')
    ax.legend(loc=(1., 0.0), frameon=False)
    pt.set_plot(ax, xticks=[], ylabel='accuracy', ylim = [0,0.8])
    ax.set_title(f'Accuracy = {score:.2f}')
    return 0

def plot_accuracy_comb(accuracies, chance):
    """
    accuracies: list or array of length 3
                [Any, Active, Rest]
    """
    labels = ['', 'Any', 'Active', 'Rest']
    colors = ['grey', 'orange', 'brown']

    fig, ax = pt.figure(figsize=(10, 10), 
                        wspace=1.4, hspace=1.8)
    pt.bar(ax=ax,y=accuracies, COLORS=colors)
    pt.set_plot(ax, xticks_labels=labels, ylabel='Accuracy', ylim = [0,0.8],
                xticks_rotation=90)
    pt.annotate(stuff=ax,
                s=f'{accuracies[0]}',
                xy=(0.05,accuracies[0]+0.05))
    pt.annotate(stuff=ax,
                s=f'{accuracies[1]}',
                xy=(0.35,accuracies[1]+0.05))
    pt.annotate(stuff=ax,
                s=f'{accuracies[2]}',
                xy=(0.65,accuracies[2]+0.08))
    pt.plt.axhline(chance, color='black', linestyle='--', label='chance level')
    #fig.savefig(f'decoding-between-accuracies.png', 
    #            format='png', dpi=600, transparent=True)
    
    return 0

def plot_confusion_matrix(cm, y, score, ax_scale=(0.8,1.), labels=['','','','','']):
    fig, ax = pt.figure(ax_scale=ax_scale)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=np.unique(y['Stim-ID']))
    disp.plot(ax=ax, 
              colorbar=False, 
              xticks_rotation='vertical')
    # Tick label font size
    ax.tick_params(axis='both', labelsize=15)

    ax.set_xticklabels(labels, 
                       rotation=90,
                       fontsize=15)
    ax.set_yticklabels(labels,
                       fontsize=15)
    ax.set_xlabel("Predicted label", fontsize=15)
    ax.set_ylabel("True label", fontsize=15)
    #fig.savefig(f'decoding-between-nosubstim-any.png', 
    #            format='png', dpi=300, transparent=True)
    ax.grid(False)
    return fig, ax

def plot_hist(scores, chance):
    fig, ax = pt.figure()
    pt.plt.hist(scores, bins=np.arange(0, 1.05, 0.05), edgecolor='grey', color="grey")
    pt.set_plot(ax, 
                ylabel='Number of\n sessions', 
                yticks = [1, 2, 3, 4])

    pt.plt.axvline(chance, color='black', linestyle='--', label='chance level')
    #fig.savefig(f'decoding-between-nosubstim-hist-None.png', 
    #            format='png', dpi=600, transparent=True)
    return fig, ax

def get_X_y_data(data, protocols, substim=True, normed=True, state=None, label_key='index'):
    """ one session -> X (trials x ROIs, mean dFoF over the last second of the stimulus), y (labels)
        label_key : episode attribute used for the labels when substim ('index', 'Image-ID', ...) """

    #  ---------------------------------------------- #
    # Transforming to the sklearn `X`, `y` variables
    #  ---------------------------------------------- #
    # X is the list of matrice response 
    # (rows = Ntrials, columns = NRois)
    # y is the label of all trials 
    # (rows = Ntrials, columns = 1(corresponding label))

    data.build_dFoF()
    print("n ROIS in this FOV ", data.nROIs)
    X_multiprotocols =  []
    y_multiprotocols = np.array([])
    for protocol in protocols: 
    
        ep = EpisodeData(data, 
                        protocol_name=protocol,
                        quantities=['dFoF', 'running'])
        
        behav_cond = compute_high_arousal_cond(ep, 
                            pre_stim = 1,
                            running_speed_threshold = 0.1, 
                            metric = "locomotion")
            
        t_window = 1.0
        t0 = max([0, ep.time_duration[0]-t_window])
        averaging_window = [t0, t0+t_window]
        averaging_window_cond = (ep.t>averaging_window[0]) &\
                                (ep.t<averaging_window[1])
        
        temp = ep.dFoF[:, :, averaging_window_cond]
        temp_act = temp[behav_cond,:,:]
        temp_rest = temp[~behav_cond,:,:]
        
        if state == None: 
            X = temp.mean(axis=2)
        elif state == 'act':
            X = temp_act.mean(axis=2)
        elif state == 'rest':
            X = temp_rest.mean(axis=2)
        

        if substim:
            y = np.array([f"{protocol}-{id}"for id in getattr(ep, label_key)])
        else: 
            y = np.repeat(protocol, temp.shape[0])

        
        if state == None: 
            y = y
        elif state == 'act':
            y = y[behav_cond]
        elif state == 'rest':
            y = y[~behav_cond]

        X_multiprotocols.append(X)
        y_multiprotocols = np.append(y_multiprotocols, y)

    X_multiprotocols_flatten = np.concatenate(X_multiprotocols)

    X = pd.DataFrame(X_multiprotocols_flatten,
                    columns=[f'ROI{i}' for i in range(data.nROIs)])
    y = pd.DataFrame(y_multiprotocols,columns=['Stim-ID'])

    if normed:
        scaler = StandardScaler()
        X = scaler.fit_transform(X, y)
        
    return X, y

def _session_trials(data, protocols, substim=True, label_key='index'):
    """
    one session, all protocols: X (trials x ROIs, mean dFoF over the last second of the stimulus),
    y (label of each trial), behav (True = active trial, running > 0.1 cm/s during the stimulus)
    """
    X_s, y_s, behav_s = [], [], []
    for protocol in protocols:
        ep = EpisodeData(data,
                         protocol_name=protocol,
                         quantities=['dFoF', 'running'])
        behav_s.append(compute_high_arousal_cond(ep,
                                                 pre_stim = 1,
                                                 running_speed_threshold = 0.1,
                                                 metric = "locomotion"))
        t_window = 1.0
        t0 = max([0, ep.time_duration[0]-t_window])
        averaging_window_cond = (ep.t>t0) & (ep.t<t0+t_window)
        X = ep.dFoF[:, :, averaging_window_cond].mean(axis=2)
        X_s.append(X)
        if substim:
            y_s.append(np.array([f"{protocol}-{id}" for id in getattr(ep, label_key)]))
        else:
            y_s.append(np.repeat(protocol, X.shape[0]))
    return np.concatenate(X_s), np.concatenate(y_s), np.concatenate(behav_s)


def _state_mask(behav, state):
    if state is None:
        return np.ones(len(behav), dtype=bool)
    if state == 'act':
        return behav
    if state == 'rest':
        return ~behav
    raise ValueError(f"state should be None, 'act' or 'rest', not {state!r}")


def get_X_y_data_sessions(SESSIONS, protocols, index = None, substim=True, normed=True, state=None,
                          label_key='index'):
    """
    X (trials x ROIs) and y (labels, column 'Stim-ID') for the decoder.

    index : int  -> that session only
            None -> pseudo-population: the ROIs of all the sessions side by side.
                    Trials are paired by label: for each label, the n first trials of that label
                    (in the chosen state) of every session, n = smallest number over the sessions.
                    Rows follow the trial order of the first session; with state=None and the same
                    stimulus sequence in every session, this is trial k of every session.
                    Sessions without the same number of trials as the first one are excluded.
    state : None (all trials), 'act' (running) or 'rest'
    label_key : episode attribute used for the labels when substim ('index', 'Image-ID', ...)

    Returns X, y, behav (active trials: one array, or one per session kept), nROIs_tot
    """
    if index is not None:
        data = Data(SESSIONS['files'][index])
        data.build_dFoF()
        print("n ROIS in this FOV ", data.nROIs)
        X, y, behav = _session_trials(data, protocols, substim=substim, label_key=label_key)
        keep = _state_mask(behav, state)
        X, y = X[keep], y[keep]
        nROIs_tot = data.nROIs

    else:
        sessions = []    # (X, y, behav) of the sessions kept
        for i, filename in enumerate(SESSIONS['files']):
            data = Data(filename)
            data.build_dFoF()
            X_i, y_i, behav_i = _session_trials(data, protocols, substim=substim, label_key=label_key)
            if i == 0:
                n_ref = len(y_i)
            print("ref : ", n_ref)
            print("file :", len(y_i))
            if len(y_i) == n_ref:
                sessions.append((X_i, y_i, behav_i))
            else:
                print(f"  -> excluded ({os.path.basename(filename)})")

        masks = [_state_mask(b, state) for _, _, b in sessions]
        y_ref = sessions[0][1]
        rows = []        # (trial of the first session, label, trial of each session)
        for label in dict.fromkeys(y_ref):              # labels in order of appearance
            trials = [np.flatnonzero((y_s == label) & m) for (_, y_s, _), m in zip(sessions, masks)]
            n = min(len(t) for t in trials)
            if n == 0:
                print(f"  label {label}: no trial in state {state!r} in at least one session -> dropped")
            for k in range(n):
                rows.append((trials[0][k], label, [t[k] for t in trials]))
        rows.sort(key=lambda r: r[0])

        X = np.concatenate([X_s[[r[2][s] for r in rows]] for s, (X_s, _, _) in enumerate(sessions)],
                           axis=1)
        y = np.array([r[1] for r in rows])
        behav = [b for _, _, b in sessions]
        nROIs_tot = X.shape[1]
        print(f"pseudo-population: {len(sessions)} sessions, {nROIs_tot} ROIs, {len(y)} trials (state={state})")

    X = pd.DataFrame(X, columns=[f'ROI{i}' for i in range(nROIs_tot)])
    y = pd.DataFrame(y, columns=['Stim-ID'])
    if normed:
        scaler = StandardScaler()
        X = scaler.fit_transform(X, y)

    return X, y, behav, nROIs_tot
