# %% [markdown]
# # Spatial organisation of the responses
#   does the response of a ROI depend on its position in the FOV? clusters? winner-take-all /
#   lateral inhibition between neighbouring L1 interneurons?
#   - everything within imaging plane (multi-plane sessions: each plane is its own FOV)
#   - chance level: categories / positions shuffled within each plane
#   - pairs closer than MIN_DISTANCE excluded (neuropil, overlapping or split ROIs look alike)
#   (methods in utils_/spatial_methods.py, response table of utils_/dynamics_methods.py)

#%%
import sys, os

sys.path += ['../../physion/src'] # add src code directory for physion
from physion.utils import plot_tools as pt
from physion.analysis.read_NWB import Data, scan_folder_for_NWBfiles

sys.path += ['../']
import utils_.dynamics_methods as dyn
import utils_.spatial_methods as sp
pt.set_style("manuscript")

DATA = os.path.join(os.path.expanduser('~'), 'DATA', 'In_Vivo_experiments')
DATASETS = {
    'Yann (WT 2022)' : os.path.join(DATA, 'NDNF-old-protocol', 'NDNF-WT-Dec-2022', 'NWBs_rebuilt'),
    'NDNF-Cre'       : os.path.join(DATA, 'Vision-survey', 'NDNF-Cre', 'NWBs'),
    'NMDAR KO'       : os.path.join(DATA, 'Vision-survey', 'NDNF-FLIP-NR1-FLOX', 'NWBs'),
}
CACHE = os.path.join(os.getcwd(), 'cache') # (shared with Responsiveness_dynamics.py)

dFoF_options = {
        'roi_to_neuropil_fluo_inclusion_factor': 1.0,
        'method_for_F0': 'sliding_percentile',
        'sliding_window': 300.,
        'percentile': 10.,
        'neuropil_correction_factor': 0.8}

MIN_DISTANCE = 20. # um
BINS = [0, 50, 100, 200, 400, 800] # um (the first bin starts at MIN_DISTANCE)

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

SESSIONS = scan_folder_for_NWBfiles(DATASETS[dataset], add_filenames_on_script=False)
data_s = []
for filename in SESSIONS['files']:
    data = Data(filename, verbose=False)
    data.build_dFoF(**dFoF_options, verbose=False)
    data_s.append(data)

positions = [sp.roi_positions(data) for data in data_s]
groups = sp.fov_groups(data_s, positions)

#%% RESPONSE TABLE (same as Responsiveness_dynamics.py, read from the cache if computed there)
table = dyn.response_table(data_s, protocols,
                           cache_file=os.path.join(CACHE, '%s.pkl' % dataset))

#%% FOV SUMMARY: ROIs per plane and distance to the nearest neighbour
import numpy as np
nn = []
for g in groups:
    D = np.linalg.norm(g['xy'][:, None]-g['xy'][None], axis=-1)
    D[np.diag_indices_from(D)] = np.inf
    nn.append(D.min(axis=1) if len(D)>1 else np.array([]))
    print('session %2i, plane %i: %3i ROIs, nearest neighbour: median %3.0f um' % (
        g['session'], g['plane'], len(g['rois']), np.median(nn[-1]) if len(nn[-1]) else np.nan))
n_rois, nn = np.array([len(g['rois']) for g in groups]), np.concatenate(nn)
print('\n%i FOVs (session x plane), ROIs per FOV: median %i [%i-%i], nearest neighbour: median %.0f um (10-90%%: %.0f-%.0f)' % (
    len(groups), np.median(n_rois), n_rois.min(), n_rois.max(), np.median(nn), *np.percentile(nn, [10, 90])))

#####################################################################################################
#%% MAPS: category of each ROI in the FOV, one session
session = 4
fig, AX = sp.plot_category_maps(data_s[session], table, session, protocols,
                                positions=positions[session])

#%% MAPS: all the sessions (any subset of the protocols of the table)
map_protocols = ["static-patch", "drifting-grating", "Natural-Images-4-repeats"]
for s, data in enumerate(data_s):
    fig, AX = sp.plot_category_maps(data, table, s, map_protocols, positions=positions[s])
    #fig.savefig('maps-%s.png' % os.path.basename(SESSIONS['files'][s]).replace('.nwb', ''), dpi=300)

#####################################################################################################
#%% NEIGHBOURS: categories of the 3 nearest neighbours vs shuffled categories
#   clusters: Pos->Pos / Neg->Neg above chance; winner-take-all: Pos->Neg above chance
neighbours = sp.neighbour_test(table, groups, min_distance=MIN_DISTANCE)
fig, AX = sp.plot_neighbour_test(neighbours)
fig.suptitle('dF/F', fontsize=8)

#%% NEIGHBOURS when the neuropil is regressed out (control)
#   categories from the dF/F with each ROI's own neuropil regressed out (whole recording)
#   like-with-like gone -> it came from the shared neuropil
#   (the neuropil also responds to the stimuli: these categories are relative to the local
#    population, use them for this control only)
for data in data_s:
    sp.build_dFoF_neuropil_regressed(data, method_for_F0=dFoF_options['method_for_F0'],
                                     percentile=dFoF_options['percentile'],
                                     sliding_window=dFoF_options['sliding_window'])
table_npreg = dyn.response_table(data_s, protocols, quantity='dFoF_npreg',
                                 cache_file=os.path.join(CACHE, '%s-npreg.pkl' % dataset))
neighbours_npreg = sp.neighbour_test(table_npreg, groups, min_distance=MIN_DISTANCE)
fig, AX = sp.plot_neighbour_test(neighbours_npreg)
fig.suptitle('dF/F - own neuropil', fontsize=8)

####################################################################
#%% DEPTH: responsiveness vs plane in the multi-plane sessions (plane 0 = most superficial)
#   slope per session (fraction per plane vs plane index), chance: planes shuffled within session
quality = [sp.roi_quality(data) for data in data_s]
depth = sp.depth_test(table, positions, quality=quality)
fig, AX = sp.plot_depth(depth)
fig, AX = sp.plot_depth(depth, quantities=['value'])

#%% DEPTH control: are the deep planes dimmer / noisier? (fewer significant ROIs without biology)
fig, AX = sp.plot_depth_quality(depth)
#####################################################################################################
#%% RESPONSE VALUES vs DISTANCE: do near ROIs respond alike to a stimulus?
profiles = {dyn.column_names(table)[c]:
                sp.distance_profile(sp.response_value_pairs(table, groups, c), groups,
                                    bins=BINS, min_distance=MIN_DISTANCE)
            for c in range(len(table['pooled']['columns']))}
fig, AX = sp.plot_distance_profiles(profiles, ylabel='z-scored response\nproduct')

#%% SIGNAL / NOISE / SPONTANEOUS CORRELATIONS vs DISTANCE
#   signal: same preferences across the stimulus conditions
#   noise: same trial-to-trial fluctuations (lateral inhibition -> negative at short distance)
#   spontaneous: dF/F during the grey screen
#   (noise and spontaneous: running speed regressed out)
signal = sp.signal_correlation(table)
noise = sp.noise_correlation(data_s, protocols,
                             cache_file=os.path.join(CACHE, '%s-noise.pkl' % dataset))
spontaneous = sp.spontaneous_correlation(data_s)
correlations = {name: sp.distance_profile(M, groups, bins=BINS, min_distance=MIN_DISTANCE)
                for name, M in [('signal', signal), ('noise', noise), ('spontaneous', spontaneous)]}
fig, AX = sp.plot_distance_profiles(correlations, ylabel='correlation')

#%% NEUROPIL CONTROL: shared contamination or shared input?
#   neuropil: the same correlations on the neuropil traces around the ROIs
#             -> decaying with distance like the ROIs: the ROI similarity can be contamination
#   neuropil regressed: each ROI's own neuropil regressed out of its trace
#             -> correlations still decaying with distance: more likely shared input
noise_np = sp.noise_correlation(data_s, protocols, quantity='neuropil',
                                cache_file=os.path.join(CACHE, '%s-noise-neuropil.pkl' % dataset))
noise_np_reg = sp.noise_correlation(data_s, protocols, regress_neuropil=True,
                                    cache_file=os.path.join(CACHE, '%s-noise-np-regressed.pkl' % dataset))
spontaneous_np = sp.spontaneous_correlation(data_s, quantity='neuropil')
spontaneous_np_reg = sp.spontaneous_correlation(data_s, regress_neuropil=True)
for name, (M_roi, M_np, M_reg) in {'noise': (noise, noise_np, noise_np_reg),
                                    'spontaneous': (spontaneous, spontaneous_np, spontaneous_np_reg)}.items():
    control = {'ROIs': correlations[name],
               'neuropil': sp.distance_profile(M_np, groups, bins=BINS, min_distance=MIN_DISTANCE),
               'ROIs - own neuropil': sp.distance_profile(M_reg, groups, bins=BINS,
                                                          min_distance=MIN_DISTANCE)}
    fig, AX = sp.plot_distance_profiles(control, ylabel='%s\ncorrelation' % name)

#%% the same without excluding the close pairs (to see what the exclusion removes)
correlations_all = {name: sp.distance_profile(M, groups, bins=[0, 20]+BINS[1:], min_distance=0)
                    for name, M in [('signal', signal), ('noise', noise), ('spontaneous', spontaneous)]}
fig, AX = sp.plot_distance_profiles(correlations_all, ylabel='correlation')
