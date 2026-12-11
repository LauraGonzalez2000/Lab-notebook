# %% [markdown]
# STUDIES ORIENTATION SENSITIVITY ON DIFFERENT DATASETS
#
# 1. one PDF per session (raw data, traces, responsiveness)
# 2. group PDF (traces, responsiveness vs angle, tuning)
# 3. orientation tuning (utils_/tuning_methods.py, see the explanations at the top of that file):
#    - pos / neg / NS: the shared responsiveness test, per contrast, all orientations pooled
#    - vector OSI, "tuned" = OSI larger than with shuffled orientation labels
#    - aligned tuning curves, cross-validated (pref. orientation chosen on other trials)
#    - statistics: one value per session
#    (replaces Orientation_Tuning-physion.py)

#%%
import os, sys

sys.path += ['../../../physion/src'] # add src code directory for physion
from physion.analysis.read_NWB import Data, scan_folder_for_NWBfiles

sys.path += ['../..']
from utils_.contrast_angle_sensitivity_methods import\
            generate_figures, \
            generate_figures_GROUP, \
            create_group_PDF, \
            figure_to_array
import utils_.tuning_methods as tm

# Variables :
test = "angle"
cell_type = 'NDNF'
#%% ##############################################################################################################
########################################       STATIC GRATINGS      ##############################################
######################################## 8 ORIENTATIONS 2 contrasts ##############################################
########################################            NDNF            ##############################################
##################################################################################################################
#%% LOAD DATA
datafolder = os.path.join(os.path.expanduser('~'), 'DATA', 'In_Vivo_experiments','Ori-contrasts', 'NDNF-Cre', 'NWBs_8ori2contrasts')
SESSIONS = scan_folder_for_NWBfiles(datafolder)
# filenames = [\
#     '2025_12_30-14-28-22',
#     '2025_12_31-14-31-29',
#     '2026_01_02-14-32-01',
#     '2026_01_16-15-28-33',
#     '2026_03_25-16-04-22',
#     '2026_04_07-15-03-44',
#     '2026_04_07-15-32-29',
#     '2026_04_07-16-34-05',
#     '2026_04_08-14-45-19',
#     ]
# SESSIONS = scan_folder_for_NWBfiles(datafolder, from_filenames=filenames)
SESSIONS['nwbfiles'] = [os.path.basename(f) for f in SESSIONS['files']]
protocol = 'ff-gratings-8orientation-2contrasts-15repeats'

dFoF_options = {'roi_to_neuropil_fluo_inclusion_factor': 1.0,
                'method_for_F0': 'sliding_percentile',
                'sliding_window': 300.,
                'percentile': 10.,
                'neuropil_correction_factor': 0.8}
data_s_ori = []
for idx, filename in enumerate(SESSIONS['files']):
    data = Data(filename, verbose=False)
    data.build_dFoF(**dFoF_options)
    data.build_running()
    data.build_facemotion()
    data.build_pupil()
    data_s_ori.append(data)
    print(idx, data.protocols)

#%% [markdown]
## ORIENTATION TUNING
#%% all sessions (~20 s). state='ACT' or 'REST' to keep only the running / resting episodes
tunings = tm.dataset_tuning(data_s_ori, protocol)
summary = tm.summary_table(tunings)
summary.round(2)

#%% example session: tuning curve of every ROI (both contrasts)
fig, AX = tm.plot_roi_grid(tunings[0])

#%% fraction of positive / negative ROIs per contrast (shared test, one line per session)
fig_resp, _ = tm.plot_responsiveness(summary)

#%% fraction of tuned ROIs per session vs chance (5%)
fig_tuned, _ = tm.plot_fraction_tuned(summary)

#%% OSI of the responsive ROIs vs shuffled labels
fig_osi, _ = tm.plot_osi_distributions(tunings)

#%% aligned tuning curves: dashed = same trials (biased), solid = cross-validated
fig_curves = {c: tm.plot_aligned_curves(tunings, c)[0] for c in tunings[0]['contrasts']}

#%% preferred orientation of the tuned ROIs
for c in tunings[0]['contrasts']:
    tm.plot_preferred(tunings, c)

#%% statistics (per session): fraction tuned vs chance, and between contrasts
for col in ['frac_tuned', 'frac_tuned_positive', 'frac_tuned_negative', 'frac_tuned_NS']:
    chance = tm.vs_chance(summary, col)
    paired = tm.compare_contrasts(summary, col)
    print(f"{col:22s} " +
          '  '.join(f"c={c:g}: {100*r['mean']:.0f}% vs 5% p={r['p']:.3f} (n={r['n']})" for c, r in chance.items()) +
          f"   c=0.5 vs 1: p={paired['p']:.3f}")

#%% [markdown]
## All individual files
#%% one PDF per session, saved in ~/Output_expe/In_Vivo/NDNF/Summary_PDF
pdf_paths = generate_figures(data_s_ori, cell_type=cell_type)

#%% [markdown]
## GROUPED ANALYSIS
#%% figs 1-5 (traces, bar plot, responsiveness vs angle), the number of bars is taken from the protocol
# add png_dir=... to also save the figures as PNGs
figs = generate_figures_GROUP(data_s_ori, test=test, ylim=[-0.3,0.2], tuning=False)
#%% + the tuning figures above (run the ORIENTATION TUNING cells first)
tuning_figs = [figure_to_array(fig_resp), figure_to_array(fig_tuned), figure_to_array(fig_curves[1.0])]
create_group_PDF(*figs, *tuning_figs, cell_type=cell_type, test=test,
                 name=f'GROUP_summary_8ori2contrasts_{cell_type}')
