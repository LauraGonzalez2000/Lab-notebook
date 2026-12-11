# %% [markdown]
# # Time course of the evoked responses
#   (adapted from Cibele's temporal-dynamics script, original in git: commit 78356d4)
#   - trial-averaged dF/F and deconvolved traces of the positive / negative ROIs
#   - datasets compared (e.g. NDNF-Cre vs NMDAR KO): early peak, sustained level, latency
#   - statistics across sessions (one value per session), not across ROIs
#   (methods in utils_/timecourse_methods.py, responsiveness test in utils_/Responsiveness_methods.py)

#%%
import sys, os

sys.path += ['../../physion/src'] # add src code directory for physion
from physion.utils import plot_tools as pt
from physion.analysis.read_NWB import Data, scan_folder_for_NWBfiles

sys.path += ['../']
import utils_.timecourse_methods as tc
pt.set_style("manuscript")

DATA = os.path.join(os.path.expanduser('~'), 'DATA', 'In_Vivo_experiments')
DATASETS = {
    'NDNF-Cre'       : os.path.join(DATA, 'Vision-survey', 'NDNF-Cre', 'NWBs'),
    'NMDAR KO'       : os.path.join(DATA, 'Vision-survey', 'NDNF-FLIP-NR1-FLOX', 'NWBs'),
    'Yann (WT 2022)' : os.path.join(DATA, 'NDNF-old-protocol', 'NDNF-WT-Dec-2022', 'NWBs_rebuilt'),
}
COLORS = {'NDNF-Cre': 'tab:grey', 'NMDAR KO': 'tab:purple', 'Yann (WT 2022)': 'tab:brown'}

dFoF_options = {
        'roi_to_neuropil_fluo_inclusion_factor': 1.0,
        'method_for_F0': 'sliding_percentile',
        'sliding_window': 300.,
        'percentile': 10.,
        'neuropil_correction_factor': 0.8}

#%% LOAD DATA (+ deconvolution of the dF/F, tc.TAU = decay time of the indicator)
datasets = ['Yann (WT 2022)']

data_per_dataset = {}
for name in datasets:
    SESSIONS = scan_folder_for_NWBfiles(DATASETS[name], add_filenames_on_script=False)
    data_per_dataset[name] = []
    for filename in SESSIONS['files']:
        data = Data(filename, verbose=False)
        data.build_dFoF(**dFoF_options, verbose=False)
        tc.build_deconvolved(data)
        data_per_dataset[name].append(data)

#%% TRACES: trial average of every ROI, for one protocol
protocol = 'static-patch'
groups = {name: tc.dataset_timecourses(data_s, protocol)
          for name, data_s in data_per_dataset.items()}
colors = [COLORS[name] for name in groups]

#####################################################################################################
#%%

#%% TIME COURSES: dF/F
fig, AX = tc.plot_timecourses(groups, 
                              quantity='dFoF', 
                              categories=('all',),
                              colors=colors, 
                              zoom_inset=False)

#%% TIME COURSES: deconvolved
fig, AX = tc.plot_timecourses(groups, quantity='Deconvolved', colors=colors, zoom_inset=False)

#%% TIME COURSES: normalized (shape only), averaged over all the ROIs
fig, AX = tc.plot_timecourses(groups, quantity='Deconvolved', colors=colors,
                              norm=True, average_by='ROIs', zoom_inset=False)

#####################################################################################################
#%% METRICS: early peak, sustained (late) level, late/peak, latency to half-peak
#   one value per session (mean over its ROIs), datasets compared across sessions
for quantity in ['dFoF', 'Deconvolved']:
    for category in ['positive', 'negative']:
        comparison = tc.compare_metrics(groups, quantity=quantity, category=category)
        fig, AX = tc.plot_metrics(comparison, colors=colors,
                                  title='%s, %s ROIs, %s' % (protocol, category, quantity))

#####################################################################################################
#%% EXAMPLE: FOV + dF/F (black) and deconvolved (green) traces of a few ROIs
data = data_per_dataset['Yann (WT 2022)'][0]
fig, AX = tc.plot_example(data, rois=range(8), tlim=[600, 640], protocol=protocol)
#fig.savefig('example-traces.svg', bbox_inches='tight')
