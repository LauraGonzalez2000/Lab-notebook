"""
Functions shared by the opto-inactivation scripts
(opto_inactivation/silencingL1_8ori2contrasts_opto.py, opto_inactivation/silencingL1_vision-survey_opto.py)
"""
import numpy as np
from scipy import stats

from physion.utils import plot_tools as pt


def plot_effect(Ep,
                roi=None,
                title='',
                contrasts=(0.5, 1),
                axes=None):
    """
    Mean trace per contrast without / with the LED (rows), and bar plot of the response amplitudes.

    Ep        : EpisodeData with 'dFoF' and 'opto'
    roi       : None (mean over ROIs) or one ROI index
    contrasts : contrasts plotted (one column each)
    axes      : layout of the trace figure, default (len(contrasts), 2)
                (only the first len(contrasts) x 2 panels are filled)
    amplitude : mean over [3000:5000] - mean over [0:3000] samples of the trial-averaged trace

    Returns : fig (traces). The bar plot is a second figure.
    """
    if axes is None:
        axes = (len(contrasts), 2)

    fig, AX = pt.figure(\
        ax_scale=(1.5,0.95),
        axes=axes,
        wspace=0.5, hspace=1, top=4.5)

    fig2, AX2 = pt.figure(\
        ax_scale=(0.75*len(contrasts),0.95),
        axes=(1,1),
        wspace=0.5, hspace=1, top=4.5)

    fig.suptitle(title)

    if roi is None:
        dFoF = Ep.dFoF.mean(axis=1)
    else:
        dFoF = Ep.dFoF[:,roi,:]

    LED_on = Ep.opto.mean(axis=1)>0
    conditions = [('vis. stim', ~LED_on),('vis. stim + OPTO', LED_on)]

    amplitudes = {}
    amplitudes_sem = {}
    for i, (label, led_cond) in enumerate(conditions):
        for j, c in enumerate(contrasts):

            ax = AX[i][j]

            trial_cond = (Ep.find_episode_cond('contrast', value=c)\
                          & led_cond)

            pt.plot(Ep.t,
                    dFoF[trial_cond].mean(axis=0),
                    stats.sem(dFoF[trial_cond], axis=0),
                    ax=ax)

            pt.annotate(ax, f'c={c:g}\n {label}',(0.5, 1),ha='center',va='bottom')

            if i==1:
                ax.axvspan(-1, 3, color='navy',alpha=0.2, lw=0, zorder=-10)

            ax.axvspan(0, 2, color='grey', alpha=0.3, lw=0, zorder=-10)
            bsl_start= 0
            bsl_end = 3000
            resp_start = 3000
            resp_end = 5000

            baseline = dFoF[trial_cond].mean(axis=0)[bsl_start:bsl_end].mean(axis=0)
            response = dFoF[trial_cond].mean(axis=0)[resp_start:resp_end].mean(axis=0)
            amplitudes[(i, j)] = response-baseline

            baseline_trials = dFoF[trial_cond][:, bsl_start:bsl_end].mean(axis=1)
            response_trials = dFoF[trial_cond][:, resp_start:resp_end].mean(axis=1)
            amplitudes_sem[(i, j)] = (response_trials - baseline_trials).std() / np.sqrt(len(response_trials))

            ax.axhline(xmin=3/8,
                       xmax=5/8,
                       y = response,
                       color="red")

            ax.axhline(xmin=0,
                       xmax=3/8,
                       y = baseline,
                       color="blue")

    # bars: for each contrast, without then with the LED
    colors_off = ["darkgray", "dimgrey"]
    colors_on = ["slateblue", "midnightblue"]
    x, y, sy, colors, labels = [], [], [], [], []
    for j, c in enumerate(contrasts):
        for i, offset in enumerate([0, 1.2]):
            x.append(2.8*j + offset)
            y.append(amplitudes[(i, j)])
            sy.append(amplitudes_sem[(i, j)])
            colors.append((colors_on if i else colors_off)[j % 2])
            labels.append(f'c={c:g}' + (' \n opto' if i else ''))

    pt.bar(y=y, x=x, sy=sy, ax=AX2, COLORS=colors)

    pt.set_plot(ax=AX2,
                num_xticks=len(x),
                xticks=x,
                xticks_labels=labels,
                ylabel='Δ ΔF/F',
                xticks_rotation=0)

    pt.set_common_ylims(AX)

    return fig
