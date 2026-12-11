# %% [markdown]
# # Rasters of the evoked responses
#   trial-averaged dF/F of all the ROIs of all the sessions, one raster per stimulus
#   (methods in utils_/raster_methods.py, responsiveness test in utils_/Responsiveness_methods.py)

# %%
import os, sys

sys.path += ['../../../physion/src'] # add src code directory for physion
import physion.utils.plot_tools as pt
from physion.analysis.read_NWB import Data, scan_folder_for_NWBfiles

sys.path += ['../..']
from utils_.Responsiveness_methods import load_episodes
from utils_.raster_methods import plot_evoked_pattern
pt.set_style('manuscript')

DATA = os.path.join(os.path.expanduser('~'), 'DATA', 'In_Vivo_experiments')
DATASETS = {
    'NDNF-Cre'       : os.path.join(DATA, 'Vision-survey', 'NDNF-Cre', 'NWBs'),
    'Yann (WT 2022)' : os.path.join(DATA, 'NDNF-old-protocol', 'NDNF-WT-Dec-2022', 'NWBs_rebuilt'),
    'NMDAR KO'       : os.path.join(DATA, 'Vision-survey', 'NDNF-FLIP-NR1-FLOX', 'NWBs'),
}

dFoF_options = {'roi_to_neuropil_fluo_inclusion_factor' : 1.0, # ratio to discard ROIs with weak fluo compared to neuropil
                'method_for_F0' : 'sliding_percentile', # either 'minimum', 'percentile', 'sliding_minimum', or 'sliding_percentile'
                'sliding_window' : 300. , # seconds (used only if METHOD= 'sliding_minimum' | 'sliding_percentile')
                'percentile' : 10. , # for baseline (used only if METHOD= 'percentile' | 'sliding_percentile')
                'neuropil_correction_factor' : 0.8 }# fraction of neuropil substracted to fluorescence

#choose TAU =0.8 for GCaMP8s!!
TAU = 1.5   #1.3   # s, decay time of the calcium indicator for the deconvolution

#%% LOAD DATA
dataset = 'Yann (WT 2022)'
SESSIONS = scan_folder_for_NWBfiles(DATASETS[dataset], add_filenames_on_script=False)

data_s = []
for filename in SESSIONS['files']:
    data = Data(filename, verbose=False)
    data.build_dFoF(**dFoF_options, verbose=False)
    data.build_correctedFluo(neuropil_correction_factor=1)
    data.build_Deconvolved(Tau=TAU, quantity='correctedFluo')
    data.build_Zscore(quantity='Deconvolved')
    data_s.append(data)

#%% EPISODES
# common protocol names (each file's own name is found, see utils_/protocol_names.py)
protocols = ['static-patch',
             'drifting-grating',
             'Natural-Images-4-repeats',
#             'looming-stim',
#             'moving-dots',
#             'drifting-surround'
]

BEHAVIOR_SPLIT = False # ACT (running during the stimulus) / REST columns

#quantities = ['dFoF'] + (['running'] if BEHAVIOR_SPLIT else [])
quantities = ['Zscore_Deconvolved'] + (['running'] if BEHAVIOR_SPLIT else [])
EP_s_per_protocol = {p: [load_episodes(data, p, quantities=quantities) for data in data_s]
                     for p in protocols}

#%% RASTERS PER PROTOCOL
for protocol in protocols:
    fig, AX, columns = plot_evoked_pattern(EP_s_per_protocol[protocol],
                                           #quantity='dFoF',
                                           quantity= 'Zscore_Deconvolved',
                                           behavior_split=BEHAVIOR_SPLIT,
                                           clustering='amplitude',   # 'PCA', 'corr_link'
                                           with_stim_inset=False,
                                           with_responsiveness=False,  # responsiveness strip
                                           only_responsive=False)     # only the responsive ROIs
    #fig.savefig(f'raster-{protocol}.png', format='png', dpi=300, transparent=True)

#%% one protocol, behavior split, only the responsive ROIs
#   (needs BEHAVIOR_SPLIT = True above for the "running" quantity)
fig, AX, columns = plot_evoked_pattern(EP_s_per_protocol['drifting-grating'],
                                        behavior_split=True, only_responsive=True)
