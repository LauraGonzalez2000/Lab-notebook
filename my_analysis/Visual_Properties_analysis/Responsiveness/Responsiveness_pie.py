# %% [markdown]
# # Responsiveness
#   the methods (and the statistical test) are in utils_/Responsiveness_methods.py

#%%
import sys, os
from pathlib import Path

sys.path += ['../../physion/src'] # add src code directory for physion
from physion.analysis.read_NWB import Data, scan_folder_for_NWBfiles

sys.path += ['../']
from utils_.Responsiveness_methods import plot_responsiveness_per_protocol,\
        responsiveness_per_protocol, study_responsiveness

DATA = os.path.join(os.path.expanduser('~'), 'DATA', 'In_Vivo_experiments')
DATASETS = {
    'NDNF-Cre'       : os.path.join(DATA, 'Vision-survey', 'NDNF-Cre', 'NWBs'),
    'Yann (WT 2022)' : os.path.join(DATA, 'NDNF-old-protocol', 'NDNF-WT-Dec-2022', 'NWBs_rebuilt'),
    'NMDAR KO'       : os.path.join(DATA, 'Vision-survey', 'NDNF-FLIP-NR1-FLOX', 'NWBs'),
}

dFoF_options = {
        'roi_to_neuropil_fluo_inclusion_factor': 1.0,
        'method_for_F0': 'sliding_percentile',
        'sliding_window': 300.,
        'percentile': 10.,
        'neuropil_correction_factor': 0.8}

#%% Load data
dataset = 'Yann (WT 2022)'
SESSIONS = scan_folder_for_NWBfiles(DATASETS[dataset], add_filenames_on_script=False)

data_s = []
for filename in SESSIONS['files']:
    data = Data(filename, verbose=False)
    data.build_dFoF(**dFoF_options, verbose=False)
    data_s.append(data)

#%%
################ PIE CHARTS RESPONSIVENESS PER PROTOCOL ##########################################
# common protocol names (each file's own name is found, see utils_/protocol_names.py)
protocols = ['static-patch',
             'drifting-grating',
             'Natural-Images-4-repeats',
#             'looming-stim',
#             'moving-dots',
#             'drifting-surround'
]
#%%
fig_responsiveness, _ = plot_responsiveness_per_protocol(data_s,
                                                        protocols=protocols,
                                                        by_average='ROI',  # or 'ROI'
                                                        behavior_split=False,  # ACT / REST
                                                        subprotocol_split=True) # one pie per stimulus
#fig_responsiveness.savefig(f'piecharts.png', format='png', dpi=600, transparent=True)
#fig_responsiveness.savefig(os.path.expanduser('~/Output_expe/In_Vivo/ANR-NDNF/responsiveness.svg'))
#%% the numbers only (no figure): list of panels with 'pos', 'neg', 'ns', 'n_rois', ...
panels = responsiveness_per_protocol(data_s, protocols, by_average='ROI',
                                     subprotocol_split=True)
#%% TIMING OF THE RESPONSE: ON / sustained / OFF (one-ring pie per protocol)
#   positive / negative / NS: same test on the dF/F as above
#   ON / sustained / OFF / ON-OFF: increase of the deconvolved activity in the windows
#   [0, 1s], end of the stimulus, [offset, offset+1s] (see the TIMING section of
#   utils_/Responsiveness_methods.py)
#   subprotocol_split: False (default) one pie per protocol, True one pie per stimulus
from utils_.Responsiveness_methods import plot_timing_per_protocol
fig_timing, _, timing_panels = plot_timing_per_protocol(data_s, 
                                                        protocols, 
                                                        by_average='ROI',
                                                        subprotocol_split=True)
#fig_timing.savefig('timing_piecharts.png', format='png', dpi=600, transparent=True)



#%%
############################################################################################################
############################## PLOT RESPONSIVENESS FOR GIVEN PROTOCOL ######################################
##################################### PER SESSION and PER ROI ##############################################
############################################################################################################
protocol = 'Natural-Images-4-repeats'
study_responsiveness(SESSIONS, protocol, index=0, dFoF_options=dFoF_options)    # one session
study_responsiveness(SESSIONS, protocol, dFoF_options=dFoF_options)             # all sessions
study_responsiveness(SESSIONS, protocol, index=[0, 3], dFoF_options=dFoF_options) # some sessions

#%% all the datasets and protocols
PROTOCOLS = {
    'static-patch'            : ['NDNF-Cre', 'Yann (WT 2022)', 'NMDAR KO'],
    'Natural-Images-4-repeats': ['NDNF-Cre', 'Yann (WT 2022)', 'NMDAR KO'],
}
for protocol, datasets in PROTOCOLS.items():
    for dataset in datasets:
        print('\n==== %s -- %s ====' % (protocol, dataset))
        SESSIONS = scan_folder_for_NWBfiles(DATASETS[dataset], add_filenames_on_script=False)
        study_responsiveness(SESSIONS, protocol, dFoF_options=dFoF_options)
