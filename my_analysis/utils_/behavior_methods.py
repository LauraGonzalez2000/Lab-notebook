"""
Functions shared by the behavior scripts
(Behavior_analysis/Locomotion-division.py, Behavior_analysis/Running_corr_coeff_behavior.py)
"""
import random
import matplotlib.pylab as plt

from physion.analysis.episodes.build import EpisodeData

from utils_.General_overview_episodes import compute_high_arousal_cond


def plot_locomotion(data,
                    protocol,
                    running_speed_threshold=0.5,
                    pupil_threshold=2.9,
                    pre_stim = 0,
                    episode_n=None):
    """
    Running speed of one episode (random if episode_n is None), its mean during the stimulus
    (dotted) and the threshold of the active / resting split (red).
    Orange: active episode, grey: resting episode.
    """
    episodes = EpisodeData(data,
                           quantities=['dFoF', 'running'],
                           protocol_name=protocol,
                           prestim_duration=pre_stim)

    HMcond = compute_high_arousal_cond(episodes,
                                       pre_stim = pre_stim,
                                       pupil_threshold = pupil_threshold,
                                       running_speed_threshold = running_speed_threshold,
                                       metric = 'locomotion')

    if episode_n is None:
        episode_n = random.randint(0, episodes.dFoF.shape[0]-1) #chosen randomly

    fig, AX = plt.subplots(1, 1, figsize=(4, 2))
    fig.subplots_adjust(hspace=0.8)

    start = int(pre_stim*1000)
    end = int(start + episodes.time_duration[0]*1000)

    start_sec = 0
    end_sec = int(episodes.time_duration[0])

    state = 'active' if HMcond[episode_n] else 'resting'
    color = 'orangered' if HMcond[episode_n] else 'grey'
    print(f"Specific episode # {episode_n} ({state})")

    AX.plot(episodes.t, episodes.running[episode_n, :],color=color)
    AX.hlines(episodes.running[episode_n, start:end].mean(axis=0),
                  xmin = start_sec,
                  xmax = end_sec,
                  color='dimgray',
                  linestyle=':')
    print("value to compare to threshold : ", episodes.running[episode_n,start:end].mean(axis=0))

    AX.axvspan(0, episodes.time_duration[0], color='lightgrey')

    AX.set_xlabel('Time (s)', fontsize=9)
    AX.set_ylabel('locomotion (cm/s)', fontsize=9)
    AX.annotate('Visual stimulation', (0.35, 1), color='black', xycoords='axes fraction', va='top', fontsize=6)
    AX.tick_params(axis='both', labelsize=7, pad=1, direction='out', length=4, width=1)
    AX.grid(False)
    AX.tick_params(axis='both', which='both', bottom=True, left=True)
    AX.axhline(running_speed_threshold, color="crimson")

    return fig, AX
