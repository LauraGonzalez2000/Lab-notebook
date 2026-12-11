# %% [markdown]
# STUDIES CONTRAST SENSITIVITY ON DIFFERENT DATASETS
#
# (merges contrast_sensitivity_SST-NDNF.py; the methods are explained at the top of
#  utils_/contrast_methods.py)
#
# - fraction of positive / negative ROIs at each contrast (shared responsiveness test)
# - contrast-response function (CRF) of positive / negative ROIs, ROIs selected on half of the
#   trials and CRF measured on the other half (cross-validated)
# - gain (slope) per session, Naka-Rushton fit of the mean CRF
# - NDNF vs SST (same protocol), orientation 0 vs 90 deg, natural images, drifting gratings
# - traces and group PDFs (generate_figures_GROUP), ROI subsets from the pooled test
#
# !! fixed ascending order of the contrasts in the 8-contrast protocols: the 0.05 trial always
#    follows the 1.0 trial -> SKIP (open symbols, left out of the gains and fits)

#%%
import os, sys

sys.path += ['../../../physion/src'] # add src code directory for physion
from physion.analysis.read_NWB import Data, scan_folder_for_NWBfiles

sys.path += ['../..']
from utils_.contrast_angle_sensitivity_methods import\
            generate_figures, \
            generate_figures_GROUP, \
            create_group_PDF
import utils_.contrast_methods as cm
import utils_.timecourse_methods as tcm

DATA = os.path.join(os.path.expanduser('~'), 'DATA', 'In_Vivo_experiments')
GRATINGS = 'ff-gratings-2orientations-8contrasts-15repeats'
DATASETS = {
    'NDNF':                   dict(folder=os.path.join(DATA, 'Ori-contrasts', 'NDNF-Cre', 'NWBs_8contrasts2ori'),
                                   protocol=GRATINGS, cell_type='NDNF', color='tab:green'),
    'SST (Cibele)':           dict(folder=os.path.join(DATA, 'Ori-contrasts', 'SST-cells_WT_Adult_V1', 'NWBs_contrast'),
                                   protocol=GRATINGS, cell_type='SST', color='tab:orange'),
    'NDNF natural images':    dict(folder=os.path.join(DATA, '2NatIm8contrasts', 'NDNF-Cre', 'NWBs'),
                                   protocol='2NaturalImages-8contrasts-15repeats', cell_type='NDNF', color='tab:green'),
    'NDNF drifting gratings': dict(folder=os.path.join(DATA, 'Vision-survey', 'NDNF-Cre', 'NWBs'),
                                   protocol='drifting-grating', cell_type='NDNF', color='tab:green'),
}
COLORS = {name: d['color'] for name, d in DATASETS.items()}

QUANTITY = 'dFoF'   # or 'Deconvolved' (removes the calcium tail of the previous trial)
SKIP = [0.05]       # first contrast of the fixed sequence (after the 1.0 trial), [] for drifting gratings

dFoF_options = {'roi_to_neuropil_fluo_inclusion_factor': 1.0,
                'method_for_F0': 'sliding_percentile',
                'sliding_window': 300.,
                'percentile': 10.,
                'neuropil_correction_factor': 0.8}


def load(name):
    """ sessions of a dataset that contain its protocol """
    data_s = []
    for filename in scan_folder_for_NWBfiles(DATASETS[name]['folder'])['files']:
        data = Data(filename, verbose=False)
        data.build_dFoF(**dFoF_options, verbose=False)
        if QUANTITY == 'Deconvolved':
            tcm.build_deconvolved(data)
        data.build_running()
        for build in [data.build_facemotion, data.build_pupil]:   # only for the session PDFs
            try:
                build()
            except Exception:
                pass
        data_s.append(data)
    return cm.with_protocol(data_s, DATASETS[name]['protocol'])


def analyse(name, data_s):
    return cm.dataset_contrast(data_s, DATASETS[name]['protocol'], quantity=QUANTITY)


def group_pdfs(name, data_s, sessions, ylim=[-0.25, 0.2]):
    """ traces + bar plot + responsiveness: all / responsive / positive / negative ROIs (pooled test) """
    d = DATASETS[name]
    tag = name.replace(' ', '_').replace('(', '').replace(')', '')
    for subset, color in [('all', 'k'), ('responsive', 'green'), ('positive', 'firebrick'), ('negative', 'mediumblue')]:
        figs = generate_figures_GROUP(data_s, test='contrast', means='session', ylim=ylim,
                                      protocols=[d['protocol']], color_trace=color,
                                      subset_rois=cm.subsets(sessions, subset))
        create_group_PDF(*figs, cell_type=d['cell_type'], test='contrast',
                         name=f'GROUP_contrast_{tag}_{subset}')

#%% ##############################################################################
############################ STATIC GRATINGS, 2 ORIENTATIONS x 8 CONTRASTS ######
############################ NDNF vs SST (Cibele's data) #########################
##################################################################################
#%% LOAD + ANALYSIS (~2 min)
pair = ['NDNF', 'SST (Cibele)']
data = {name: load(name) for name in pair}
results = {name: analyse(name, data[name]) for name in pair}
summary = cm.summary_table(results, skip=SKIP)
summary.groupby('dataset')[['nROIs', 'frac_positive', 'frac_negative',
                            'gain_positive', 'gain_negative', 'gain_all']].mean().round(3)

#%% % of positive / negative ROIs at each contrast (open symbols: SKIP)
fig, AX = cm.plot_fraction_vs_contrast(results, COLORS, skip=SKIP)

#%% CRF of positive / negative ROIs (selected with all the contrasts, cross-validated) + Naka-Rushton
fig, AX = cm.plot_crf(results, COLORS, skip=SKIP)

#%% ROIs selected at one contrast: cross-validated (solid) vs same trials (dashed)
# (former "positive at the lowest contrast" / "negative at the highest contrast" subsets)
fig, AX = cm.plot_crf(results, COLORS, at=0.05, show_same=True, fit=False, skip=SKIP)
fig, AX = cm.plot_crf(results, COLORS, at=1.0, show_same=True, fit=False, skip=SKIP)

#%% gain per session (slope of the CRF without SKIP), Mann-Whitney NDNF vs SST
fig, AX = cm.plot_gains(summary, COLORS)

#%% orientation 0 vs 90 deg (paired per session)
for name in pair:
    fig, AX = cm.plot_by_other(results[name], skip=SKIP)
    fig.suptitle(name, fontsize=8)

#%% statistics (one value per session)
for col in ['frac_positive', 'frac_negative', 'gain_positive', 'gain_negative', 'gain_all',
            'frac_slope_positive', 'frac_slope_negative']:
    r = cm.compare_datasets(summary, col)
    means = summary.groupby('dataset', sort=False)[col].mean()
    print(f"{col:22s} " + '  '.join(f'{n}: {means[n]:.3f} (n={k})' for n, k in zip(r['names'], r['n'])) +
          f"   Mann-Whitney p={r['p']:.4f}")

#%% traces + group PDFs (slow: ~2 min per PDF)
for name in pair:
    group_pdfs(name, data[name], results[name])

#%% one PDF per session (optional)
pdf_paths = generate_figures(data['NDNF'], cell_type='NDNF')

#%% ##############################################################################
############################ NATURAL IMAGES, 2 IMAGES x 8 CONTRASTS, NDNF ########
##################################################################################
#%%
name = 'NDNF natural images'
data[name] = load(name)
results[name] = analyse(name, data[name])
one = {name: results[name]}
fig, AX = cm.plot_fraction_vs_contrast(one, COLORS, skip=SKIP)
fig, AX = cm.plot_crf(one, COLORS, skip=SKIP)
fig, AX = cm.plot_by_other(results[name], skip=SKIP)      # image 1 vs image 2
#%%
group_pdfs(name, data[name], results[name], ylim=[-0.15, 0.15])

#%% ##############################################################################
############################ DRIFTING GRATINGS, 3 CONTRASTS, NDNF (vision survey) #
##################################################################################
# random order and long inter-stimulus intervals here: no SKIP
#%%
name = 'NDNF drifting gratings'
data[name] = load(name)
results[name] = analyse(name, data[name])
one = {name: results[name]}
fig, AX = cm.plot_fraction_vs_contrast(one, COLORS)
fig, AX = cm.plot_crf(one, COLORS, fit=False)
#%%
group_pdfs(name, data[name], results[name])
