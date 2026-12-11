# %%
import numpy as np
import sys, os

sys.path += ['../../physion/src'] # add src code directory for physion
from physion.utils import plot_tools as pt
from physion.analysis.read_NWB import Data, scan_folder_for_NWBfiles
from physion.analysis.episodes.build import EpisodeData

from pathlib import Path
from scipy import stats

pt.set_style('manuscript')

#%%
#functions
sys.path += ['../']
from utils_.opto_methods import plot_effect

#%%
# Other datasets (different base folders):
# 8ori2contrasts: E:/DATA/In_Vivo_experiments/opto/ffSG-8ori-2contrasts-opto/NDNF-Cre/NWBs/
#     2026_08_17-12-18-40.nwb, 2026_08_17-14-17-42.nwb
# stg old config: ~/DATA/In_Vivo_experiments/Other/test_opto/2025_10_03/NWBs_/
#     2025_10_03-12-02-05.nwb, 2025_10_03-14-48-12.nwb

# %%
datafolder = os.path.join(Path("E:/"), 'DATA', 'In_Vivo_experiments','opto', 'ffSG-8ori-2contrasts-opto','NDNF-Cre','NWBs')
SESSIONS = scan_folder_for_NWBfiles(datafolder)
SESSIONS['nwbfiles'] = [os.path.basename(f) for f in SESSIONS['files']]
dFoF_options = {'roi_to_neuropil_fluo_inclusion_factor': 1.0,
                'method_for_F0': 'sliding_percentile',
                'sliding_window': 300.,
                'percentile': 10.,
                'neuropil_correction_factor': 0.7}

data_s = []
for idx, filename in enumerate(SESSIONS['files']):
    data = Data(filename, verbose=False)
    data.build_dFoF(**dFoF_options)
    data.build_running()
    data.build_facemotion()
    data.build_pupil()
    data_s.append(data)
    print(idx, data.protocols)

#%% AVERAGE ALL ROIS
index = 1
NEUROPIL_FACTOR = 0.7
data = Data(SESSIONS['files'][index])
data.build_dFoF(neuropil_correction_factor=NEUROPIL_FACTOR)
Ep = EpisodeData(data, protocol_id=0, quantities=['dFoF', 'opto'], verbose=True)

#%%
fig = plot_effect(Ep, 
            title='%s\n **ALL ROIs (mean dFoF) **\n\n' % data.filename+\
                'neuropil-substraction-factor=%.2f' % NEUROPIL_FACTOR)

#%% ALL ROIS ONE BY ONE
NEUROPIL_FACTOR = 0.7
data = Data(SESSIONS['files'][index])
data.build_dFoF(neuropil_correction_factor=NEUROPIL_FACTOR)
Ep = EpisodeData(data, protocol_id=0, quantities=['dFoF', 'opto'])
for roi in range(data.nROIs):
    fig = plot_effect(Ep, roi=roi,
                title='%s, ROI #%i \n' % (data.filename, roi)+\
                    'neuropil-substraction-factor=%.2f' % NEUROPIL_FACTOR)
    

#%% ALL angles ONE BY ONE
sys.path += ['../']
from utils_.General_overview_episodes import\
        plot_dFoF_of_protocol

protocols = ['ffSG-8ori-2ctrst+1sPrePostOpto']
#%%
#add bars at the end to quantify
ylim = [-0.3,0.4]   
fig_traces, _     = plot_dFoF_of_protocol(data_s=[data_s[1]], 
                                          protocol=protocols[0], 
                                          ylim=ylim, 
                                          norm=True, 
                                          opto=True)
#%%
ylim = [-0.3,0.4]
for i in range(15):
    fig_traces, _     = plot_dFoF_of_protocol(data_s=data_s, 
                                            index=i,
                                            protocol=protocols[0], 
                                            ylim=ylim, 
                                            norm=True, 
                                            opto=True)