# %% [markdown]
# # Positive vs negative responses
#   - average traces of the positive / negative / not significant ROIs (sessions pooled)
#   - fraction of the responsive ROIs that are negative, per session
#   (methods and statistical test in utils_/Responsiveness_methods.py)

# %%
import os, sys

sys.path += ['../../../physion/src'] # add src code directory for physion
import physion.utils.plot_tools as pt
from physion.analysis.read_NWB import Data, scan_folder_for_NWBfiles

sys.path += ['../..']
from utils_.Responsiveness_methods import plot_traces_by_responsiveness, plot_negative_fraction
pt.set_style('manuscript')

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

#%% LOAD DATA
dataset = 'Yann (WT 2022)'
SESSIONS = scan_folder_for_NWBfiles(DATASETS[dataset], add_filenames_on_script=False)

data_s = []
for filename in SESSIONS['files']:
    data = Data(filename, verbose=False)
    data.build_dFoF(**dFoF_options, verbose=False)
    data_s.append(data)

# common protocol names (each file's own name is found, see utils_/protocol_names.py)
protocols = ['static-patch', 'drifting-grating', 'Natural-Images-4-repeats']

#%% AVERAGE TRACES PER RESPONSIVENESS CLASS (all sessions pooled)
for protocol in protocols:
    fig, AX = plot_traces_by_responsiveness(data_s, protocol)
    #fig.savefig(f'traces-by-class-{protocol}.png', dpi=300)

#%% same for a single session
plot_traces_by_responsiveness([data_s[0]], 'static-patch')

#%% FRACTION OF THE RESPONSIVE ROIs THAT ARE NEGATIVE, per session
fig, ax, results = plot_negative_fraction(data_s, protocols)
ax.set_title(dataset)
