# %% [markdown]
# # Responsiveness dynamics
#   how the response of each ROI changes across stimuli and behavioral states
#   - one table (ROI x stimulus x state), computed once and cached
#   - alluvial plots, raster of the response values, stimulus similarity, ACT vs REST test
#   (methods in utils_/dynamics_methods.py, statistical test in utils_/Responsiveness_methods.py)

#%%
import sys, os

sys.path += ['../../../physion/src'] # add src code directory for physion
from physion.utils import plot_tools as pt
from physion.analysis.read_NWB import Data, scan_folder_for_NWBfiles

sys.path += ['../..']
import utils_.dynamics_methods as dyn
pt.set_style("manuscript")

DATA = os.path.join(os.path.expanduser('~'), 'DATA', 'In_Vivo_experiments')
DATASETS = {
    'Yann (WT 2022)'  : os.path.join(DATA, 'NDNF-old-protocol', 'NDNF-WT-Dec-2022', 'NWBs_rebuilt'),
    'NDNF-Cre'        : os.path.join(DATA, 'Vision-survey', 'NDNF-Cre', 'NWBs'),
    'NMDAR KO'        : os.path.join(DATA, 'Vision-survey', 'NDNF-FLIP-NR1-FLOX', 'NWBs'),
    '2ori-8contrasts' : os.path.join(DATA, 'Ori-contrasts', 'NDNF-Cre', 'NWBs_8contrasts2ori'),
}
# tables computed once per dataset and protocol list (recomputed if the files or the test change)
CACHE = os.path.join(os.getcwd(), 'cache') # (cells run from this script's folder)

dFoF_options = {
        'roi_to_neuropil_fluo_inclusion_factor': 1.0,
        'method_for_F0': 'sliding_percentile',
        'sliding_window': 300.,
        'percentile': 10.,
        'neuropil_correction_factor': 0.8}

#%% LOAD DATA
dataset = 'Yann (WT 2022)'
# common protocol names (each file's own name is found, see utils_/protocol_names.py)
protocols = ["static-patch",
             "drifting-grating",
             "Natural-Images-4-repeats",
#             "moving-dots",
#             "random-dots",
#             "looming-stim",
             ]
#dataset, protocols = '2ori-8contrasts', ["ff-gratings-2orientations-8contrasts-15repeats"]

SESSIONS = scan_folder_for_NWBfiles(DATASETS[dataset], add_filenames_on_script=False)
data_s = []
for filename in SESSIONS['files']:
    data = Data(filename, verbose=False)
    data.build_dFoF(**dFoF_options, verbose=False)
    data_s.append(data)

#%% RESPONSE TABLE: every ROI x stimulus x state (all / ACT / REST), one pass, cached
table = dyn.response_table(data_s, protocols,
                           cache_file=os.path.join(CACHE, '%s.pkl' % dataset))
print(dyn.column_names(table, split=False))
print(dyn.column_names(table, split=True))

#####################################################################################################
#%% ALLUVIAL: categories of the ROIs between two protocols (all episodes of each protocol)
col1 = dyn.column_index(table, "Natural-Images-4-repeats")
col2 = dyn.column_index(table, "static-patch")
fig, ax = dyn.plot_alluvial(table, col1, col2, state1='all')

#%% ALLUVIAL: between two stimulus conditions (split=True, names as printed above)
# col1 = dyn.column_index(table, "drifting-grating", "angle=0", split=True)
# col2 = dyn.column_index(table, "drifting-grating", "angle=90", split=True)
# fig, ax = dyn.plot_alluvial(table, col1, col2, split=True)

#%% ALLUVIAL: the same protocol in REST and ACT
fig, ax = dyn.plot_alluvial(table, col1, col1, state1='REST', state2='ACT')

#####################################################################################################
#%% RASTER: response value of every ROI for every stimulus condition
fig, ax = dyn.plot_value_raster(table, state='all', split=True)
#fig.savefig('encoding-rasterFOV.png', dpi=600, transparent=True, bbox_inches="tight")

#####################################################################################################
#%% SIMILARITY: stimulus x stimulus correlation of the population responses
similarity = dyn.stimulus_similarity(table, 'all', split=True)
fig, ax = dyn.plot_similarity(table, similarity, title='all episodes')

#%% SIMILARITY: ACT responses vs REST responses
similarity_act_rest = dyn.stimulus_similarity(table, 'ACT', 'REST', split=True)
fig, ax = dyn.plot_similarity(table, similarity_act_rest, title='ACT (rows) vs REST (columns)')

#%% ACT vs REST: same stimulus vs shuffled stimulus pairs (permutation test)
test = dyn.act_rest_similarity_test(table, split=True, n_shuffles=1000)
fig, ax = dyn.plot_act_rest_test(table, test)
