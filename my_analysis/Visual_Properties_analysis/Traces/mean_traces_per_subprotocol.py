# %% [markdown]
# # Mean traces per stimulus condition
#   one panel per condition (e.g. contrast x orientation), mean +/- sem across sessions
#   (each session: mean trace of its selected ROIs), the ROIs selected by the responsiveness test
#   (methods in utils_/timecourse_methods.py, test in utils_/Responsiveness_methods.py)
#
#   ROIS: any of 'positive', 'negative', 'responsive' (positive and negative merged),
#         'NS', 'all'  -> one color each in the same panels
#   SELECTION: 'protocol'  -> ROIs responsive to the protocol (all episodes pooled): the same
#                             ROIs in every panel (contrast series...)
#              'condition' -> ROIs responsive to each condition separately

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
    'NDNF 2ori-8contrasts'      : os.path.join(DATA, 'Ori-contrasts', 'NDNF-Cre', 'NWBs_8contrasts2ori'),
    'SST 2ori-8contrasts (Cibele)': os.path.join(DATA, 'Ori-contrasts', 'SST-cells_WT_Adult_V1', 'NWBs_contrast'),
    'NDNF 2NatIm-8contrasts'    : os.path.join(DATA, '2NatIm8contrasts', 'NDNF-Cre', 'NWBs'),
    'NDNF-Cre (vision survey)'  : os.path.join(DATA, 'Vision-survey', 'NDNF-Cre', 'NWBs'),
    'Yann (WT 2022)'            : os.path.join(DATA, 'NDNF-old-protocol', 'NDNF-WT-Dec-2022', 'NWBs_rebuilt'),
    'NDNF NMDAR KO'             : os.path.join(DATA, 'Vision-survey', 'NDNF-FLIP-NR1-FLOX', 'NWBs'),
}

dFoF_options = {'roi_to_neuropil_fluo_inclusion_factor': 1.0,
                'method_for_F0': 'sliding_percentile',
                'sliding_window': 300.,
                'percentile': 10.,
                'neuropil_correction_factor': 0.8}

#choose TAU =0.8 for GCaMP8s!!
TAU = 1.5   #1.3   # s, decay time of the calcium indicator for the deconvolution

def load(dataset):
    SESSIONS = scan_folder_for_NWBfiles(DATASETS[dataset], add_filenames_on_script=False)
    data_s = []
    for filename in SESSIONS['files']:
        data = Data(filename, verbose=False)
        data.build_dFoF(**dFoF_options, verbose=False)
        data.build_correctedFluo(neuropil_correction_factor=1)
        data.build_Deconvolved(Tau=TAU, quantity='correctedFluo')
        data.build_Zscore(quantity='Deconvolved')
        data_s.append(data)
    return data_s

ROIS = ('all',)   # or ('responsive',), ('positive',), ('all',), ...
#ROIS = ('responsive') 
SELECTION = 'protocol'            # or 'condition'
BEHAVIOR_SPLIT = False            # True: REST (solid) and ACT (dashed) traces

#####################################################################################################
#%% STATIC GRATINGS, 2 orientations x 8 contrasts: NDNF
dataset = 'NDNF 2ori-8contrasts'
data_s = load(dataset)
fig, AX, sessions = tc.plot(data_s, 'ff-gratings-2orientations-8contrasts-15repeats', dataset)

#%% STATIC GRATINGS, 2 orientations x 8 contrasts: SST (Cibele's data)
dataset = 'SST 2ori-8contrasts (Cibele)'
data_s = load(dataset)
fig, AX, sessions = tc.plot(data_s, 'ff-gratings-2orientations-8contrasts-15repeats', dataset)

#%% NATURAL IMAGES, 2 images x 8 contrasts: NDNF
dataset = 'NDNF 2NatIm-8contrasts'
data_s = load(dataset)
fig, AX, sessions = tc.plot(data_s, '2NaturalImages-8contrasts-15repeats', dataset)

#%% VISION SURVEY: NDNF
dataset = 'NDNF-Cre (vision survey)'
data_s = load(dataset)
for protocol in ['static-patch', 'drifting-grating', 'Natural-Images-4-repeats']:
    fig, AX, sessions = tc.plot(data_s, protocol, dataset)

#%% YANN's DATASET (WT 2022)
dataset = 'Yann (WT 2022)'
data_s = load(dataset)
#%%
for protocol in ['static-patch', 
                 'drifting-grating', 
                 'Natural-Images-4-repeats'
                 ]:
    #fig, AX, sessions = tc.plot(data_s, 
    #                            protocol, 
    #                            dataset, 
    #                            quantity='dFoF',
    #                            rois=ROIS, 
    #                            SELECTION=SELECTION, 
    #                            BEHAVIOR_SPLIT=BEHAVIOR_SPLIT)
    #fig.savefig('avg_traces_dFoF-%s.png' % protocol, dpi=600, transparent=True)
    fig, AX, sessions = tc.plot(data_s, 
                                protocol, 
                                dataset, 
                                quantity='Zscore_Deconvolved',
                                rois=ROIS,                      
                                SELECTION=SELECTION, 
                                BEHAVIOR_SPLIT=BEHAVIOR_SPLIT)
    #fig.savefig('avg_traces_deconv-%s.png' % protocol, dpi=600, transparent=True)

#%% NDNF NMDAR-KO
dataset = 'NDNF NMDAR KO'
data_s = load(dataset)
for protocol in ['static-patch', 'drifting-grating', 'Natural-Images-4-repeats']:
    fig, AX, sessions = tc.plot(data_s, protocol, dataset)
    #fig.savefig('avg_traces-%s.png' % protocol, dpi=600, transparent=True)

#%% NDNF NMDAR-KO: red cells (KO) vs green-only cells (WT if the KO is specific)


# same responsiveness test, then each ROI selection split by the red-cell labels
# (few green cells per session: compare with care, N / n in the legend)
for data in data_s:
    print('%s: %i ROIs, %i red, %i green' % (data.filename, data.nROIs, data.redcell.sum(),
                                             (~data.redcell).sum()))
for protocol in ['static-patch', 'drifting-grating', 'Natural-Images-4-repeats']:
    figs, sessions = tc.plot(data_s, protocol, dataset, rois=('all', 'positive', 'negative'),
                          cells=('red', 'green'))

