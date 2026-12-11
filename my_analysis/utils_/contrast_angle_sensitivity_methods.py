# %% [markdown]P
# FUNCTONS USEFUL TO PLOT RESPONSIVENESS

# %% PACKAGES
import os, sys, tempfile
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

sys.path += ['../../physion/src'] # add src code directory for physion
from physion.analysis.episodes.build import EpisodeData
from physion.analysis.episodes.trial_statistics import pre_post_statistics
from physion.dataviz.imaging import show_CaImaging_FOV
from physion.dataviz.raw import plot as plot_raw
from physion.utils import plot_tools as pt
from physion.analysis.protocols.orientation_tuning import\
        plot_orientation_tuning_curve,\
        plot_selectivity, \
        plot_responsiveness
from physion.analysis.protocols.orientation_tuning import compute_tuning_response_per_cells,\
                                                          plot_orientation_tuning_curve, \
                                                          plot_selectivity, \
                                                          plot_responsiveness
from physion.analysis.read_NWB import Data


from utils_.General_overview_episodes import\
        plot_dFoF_of_protocol,\
        plot_dFoF_per_protocol,\
        plot_barplot_of_protocol
from utils_.Responsiveness_methods import\
        plot_protocol_responsiveness,\
        plot_resp_vs_param

#from Visual_Properties_analysis.Orientation_Tuning import compute_tunings2

from utils_.PDF_layout import PDF, PDF2, PDF3, PDF_ori_tuning, PDF_contrast_sensitivity, \
        figure_to_array   # re-exported: scripts import it from here
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
import time
import matplotlib.pyplot as plt



#%% FUNCTIONS

# PDFs go to OUTPUT_ROOT/<cell_type>/Summary_PDF unless an output_dir is given
OUTPUT_ROOT = os.path.join(os.path.expanduser('~'), 'Output_expe', 'In_Vivo')
EXCLUDED_PROTOCOLS = ['grey-10min', 'black-2min', 'quick-spatial-mapping']
TUNING_TEST_PROPS = dict(interval_pre=[-1.,0],
                         interval_post=[1.,2.],
                         test='ttest',
                         sign='positive')


def _output_dir(cell_type='', output_dir=None):
    """Folder where the PDFs are saved (created if needed)."""
    if output_dir is None:
        output_dir = os.path.join(OUTPUT_ROOT, cell_type, 'Summary_PDF')
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def _stim_protocols(data):
    return [p for p in data.protocols if p not in EXCLUDED_PROTOCOLS]

def _n_conditions(ep):
    """Number of stimulus conditions (all varied parameters except 'repeat')."""
    return int(np.prod([len(v) for k, v in ep.varied_parameters.items() if k != 'repeat']))

def n_conditions(data, protocol):
    """Number of stimulus conditions of a protocol, e.g. 16 for 8 orientations x 2 contrasts."""
    ep = EpisodeData(data, protocol_name=protocol, quantities=['dFoF'], verbose=False)
    return _n_conditions(ep)

def _check_subplots_n(subplots_n, n):
    """Use the protocol's number of conditions unless subplots_n is forced."""
    if subplots_n is None:
        return n
    if subplots_n != n:
        print(f"Warning: subplots_n={subplots_n} but the protocol has {n} conditions")
    return subplots_n

def find_available_settings(data, debug=False):

    settings = {'running': {'fig_fraction': 1,
                                                   'subsampling': 1,
                                                   'color': '#1f77b4'},
                'facemotion': {'fig_fraction': 1,
                                                   'subsampling': 1,
                                                   'color': 'purple'},
                'pupil': {'fig_fraction': 2,
                                                  'subsampling': 1,
                                                  'color': '#d62728'},
                'CaImaging': {'fig_fraction': 10,
                                                   'subsampling': 1,
                                                   'subquantity': 'dF/F',
                                                   'color': '#2ca02c'}}

    attributes = ['facemotion', 'pupil', 'dFoF']
    
    missing = [attr for attr in attributes if not hasattr(data, attr)]  # for objects

    if debug:
        if missing:
            print(f"Missing attributes: {missing}")
        else:
            print("All attributes exist")
    
    if missing==['pupil']:
        if debug:
            print("only pupil diameter missing")
        settings = {'running': {'fig_fraction': 1,
                                                   'subsampling': 1,
                                                   'color': '#1f77b4'},
                        'facemotion': {'fig_fraction': 1,
                                                   'subsampling': 1,
                                                   'color': 'purple'},
                        'CaImaging': {'fig_fraction': 10,
                                                   'subsampling': 1,
                                                   'subquantity': 'dF/F',
                                                   'color': '#2ca02c'}}
    
    if missing==['facemotion']:
        if debug:
            print("only pupil missing")
        settings = {'running': {'fig_fraction': 1,
                                               'subsampling': 1,
                                               'color': '#1f77b4'},
                        'pupil': {'fig_fraction': 2,
                                          'subsampling': 1,
                                          'color': '#d62728'},
                        'CaImaging': {'fig_fraction': 10,
                                               'subsampling': 1,
                                               'subquantity': 'dF/F',
                                               'color': '#2ca02c'}}
        
    if missing==['dFoF']:
        if debug:
            print("only Ca imaging missing")
        settings = {'running': {'fig_fraction': 1,
                                               'subsampling': 1,
                                               'color': '#1f77b4'},
                    'facemotion': {'fig_fraction': 1,
                                                   'subsampling': 1,
                                                   'color': 'purple'},
                    'pupil': {'fig_fraction': 2,
                                          'subsampling': 1,
                                          'color': '#d62728'}}
                        
    
    if missing==['facemotion', 'pupil']:
        if debug:
            print('facemotion and pupil missing')
        settings = {'running': {'fig_fraction': 1,
                                               'subsampling': 1,
                                               'color': '#1f77b4'},
                    'CaImaging': {'fig_fraction': 10,
                                               'subsampling': 1,
                                               'subquantity': 'dF/F',
                                               'color': '#2ca02c'}}

    # physion's default roiIndices='all' gives data.valid_roiIndices (original suite2p
    # indices), but data.dFoF only has the valid ROIs: it crashes as soon as one ROI
    # was discarded. Give the rows of data.dFoF instead.
    if 'CaImaging' in settings and hasattr(data, 'dFoF'):
        settings['CaImaging']['roiIndices'] = np.arange(data.dFoF.shape[0])

    return settings

def get_roiIndex(data, type='pos', protocol="Natural-Images-4-repeats", rng=None):
    """Pick one example ROI of the given type. rng: numpy Generator (fixed seed by default,
    so the same ROI is picked on every run)."""
    if rng is None:
        rng = np.random.default_rng(0)
    
    session_summary = {'significant':[], 'value':[]}

    ep = EpisodeData(data,
                        protocol_name=protocol,
                        quantities=['dFoF'], 
                        verbose=False)
    t0 = max([0, ep.time_duration[0]-1.5])
    stat_test_props = dict(interval_pre=[-1.5,0],                                   
                                interval_post=[t0, t0+1.5],                                   
                                test='ttest', 
                                sign='both')

    for roi_n in range(data.nROIs):
        
        roi_summary_data = pre_post_statistics(ep,
                                               episode_cond = ep.find_episode_cond(),
                                               response_args = dict(index=roi_n),
                                               response_significance_threshold=0.05,
                                               stat_test_props=stat_test_props,
                                               repetition_keys=list(ep.varied_parameters.keys()))
        
        session_summary['significant'].append(bool(roi_summary_data['significant']))
        session_summary['value'].append(roi_summary_data['value'])

    resp_cond = session_summary['significant']
    pos_cond = resp_cond.copy()
    neg_cond = resp_cond.copy()
 
    for i in range(len(resp_cond)):
        if  resp_cond[i]==True:
            if session_summary['value'][i]>0:
                pos_cond[i]=True
                neg_cond[i]=False
            else: 
                pos_cond[i]=False
                neg_cond[i]=True

    pos_roi = np.where(pos_cond)[0]
    neg_roi = np.where(neg_cond)[0]
    ns_roi = np.where(~np.array(resp_cond))[0]

    found = True

    if type=='pos':
        if len(pos_roi) > 0:
            roiIndex = rng.choice(pos_roi)
        else:
            print("No positive ROIs found — choosing from non-significant set instead.")
            found = False
            roiIndex = rng.choice(ns_roi)

    elif type=='neg':
        if len(neg_roi) > 0:
            roiIndex = rng.choice(neg_roi)
        else:
            print("No negative ROIs found — choosing from non-significant set instead.")
            roiIndex = rng.choice(ns_roi)
            found = False

    elif type=='ns':
        if len(ns_roi) >0: 
            roiIndex = rng.choice(ns_roi) 
        else : 
            print("No ns ROIs found — choosing from significant set instead.")
            try : 
                roiIndex = rng.choice(pos_roi)
                found = False
            except : 
                roiIndex = rng.choice(neg_roi)
                found = False


    return roiIndex, found

def plot_protocol_ddFoF(ep, AX, idx, protocol="", subplots_n=16):

    ax = AX[idx] if idx is not None else AX

    t0 = max([0, ep.time_duration[0]-1.5])
    stat_test_props = dict(interval_pre=[-1.5,0],                                   
                            interval_post=[t0, t0+1.5],                                   
                            test='ttest', 
                            sign='both')
    
    summary_data = pre_post_statistics(ep,
                                       episode_cond = ep.find_episode_cond(),
                                       response_args = {},
                                       response_significance_threshold=0.05,
                                       stat_test_props=stat_test_props,
                                       repetition_keys=['repeat'],
                                       nMin_episodes=5,
                                       multiple_comparison_correction=True,
                                       loop_over_cells=False,
                                       verbose=True)
    
    mean_vals = [float(np.ravel(v)[0]) if np.size(v) > 0 else np.nan for v in summary_data['value']]

    target_len = subplots_n #generalize
    if len(mean_vals) < target_len:
        mean_vals.extend([np.nan] * (target_len - len(mean_vals)))
    else:
        mean_vals = mean_vals[:target_len]


    x = np.arange(target_len) #generalize
    ax.bar(x, mean_vals, alpha=0.8, capsize=4)
    ax.set_xticks(x)
    ax.set_title(f"{protocol.replace('Natural-Images-4-repeats','natural-images')}")
    ax.axhline(0, color='black', linewidth=0.8)

    if idx==0:
        AX[0].set_ylabel('variation dFoF')

def session_figures(data, subplots_n=None, seed=0):
    """All the figures of the individual-session PDF, as RGB arrays."""
    dict_annotation = {'name': data.filename,
                       'Subject_ID': data.metadata['subject_ID'],
                       'protocol': data.metadata['protocol']}

    settings = find_available_settings(data)
    protocols = _stim_protocols(data)
    protocol = protocols[0]

    ep = EpisodeData(data, protocol_name=protocol, quantities=['dFoF'], verbose=False)
    subplots_n = _check_subplots_n(subplots_n, _n_conditions(ep))
    rng = np.random.default_rng(seed)

    ################################# FIGURES ###############################################################

    fig1, AX1 = pt.figure(axes=(3,1), figsize=(1.4,3), wspace=0.15)
    show_CaImaging_FOV(data, key='meanImg',cmap=pt.get_linear_colormap('k', 'tab:green'),NL=2, ax=AX1[0])
    show_CaImaging_FOV(data, key='max_proj',cmap=pt.get_linear_colormap('k', 'tab:green'),NL=2, ax=AX1[1])
    show_CaImaging_FOV(data, key='meanImg',cmap=pt.get_linear_colormap('k', 'tab:green'),NL=2,  ax=AX1[2])

    zoom_area = [[(2/20)*data.t_dFoF[-1], (3/20)*data.t_dFoF[-1]],
                 [(15/20)*data.t_dFoF[-1], (16/20)*data.t_dFoF[-1]]]

    fig2, _ = plot_raw(data,
                       tlim=[0, data.t_dFoF[-1]],
                       settings=settings,
                       fig_args=dict(ax_scale=(9,3)),
                       zoom_area=[tuple(z) for z in zoom_area])
    fig3, _ = plot_raw(data, tlim=zoom_area[0], settings=settings, fig_args=dict(ax_scale=(9,3)))
    fig4, _ = plot_raw(data, tlim=zoom_area[1], settings=settings, fig_args=dict(ax_scale=(9,3)))

    fig5, _ = plot_dFoF_of_protocol(data_s=[data], protocol=protocol, subplots_n=subplots_n)

    fig10, AX10 = pt.figure(axes = (len(protocols),1),figsize=(1.4,8) )
    plot_protocol_ddFoF(ep=ep, AX=AX10, idx=None, protocol=protocol, subplots_n=subplots_n)

    examples = []
    for roi_type in ['pos', 'neg', 'ns']:
        roiIndex, found = get_roiIndex(data, type=roi_type, protocol=protocol, rng=rng)
        fig, _ = plot_dFoF_per_protocol(data_s=[data], protocols=protocol, split=False,
                                        index=roiIndex, found=found)
        examples.append(fig)
    fig6, fig7, fig8 = examples

    fig9, AX9 = pt.figure(axes = (len(protocols),1))
    plot_protocol_responsiveness(ep, data.nROIs, AX=AX9, protocol=protocol)

    figs = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]
    arrays = [figure_to_array(f) for f in figs]
    for f in figs:
        plt.close(f)   # otherwise 10 figures per session stay open

    return dict_annotation, arrays

def generate_figures(data_s, subplots_n=None, cell_type='', output_dir=None, seed=0):
    """
    One PDF per session.

    subplots_n : number of conditions in the bar plots (None = taken from the protocol)
    output_dir : folder of the PDFs (None = OUTPUT_ROOT/<cell_type>/Summary_PDF)
    seed       : seed for the choice of the example ROIs

    Returns the list of saved PDF paths.
    """
    start_time = time.time()
    paths = []
    for i, data in enumerate(data_s):
        dict_annotation, arrays = session_figures(data, subplots_n=subplots_n, seed=seed)
        paths.append(create_PDF(dict_annotation, *arrays, cell_type=cell_type, output_dir=output_dir))
        print(f"session {i+1}/{len(data_s)} done: {time.time() - start_time:.1f} s")
    return paths

def create_PDF(dict_annotation, fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10,
               cell_type='', output_dir=None):
    """Saves the 3-page summary of one session. Returns the PDF path."""
    pdf1 = PDF()
    pdf1.fill_PDF(dict_annotation, fig1, fig2, fig3, fig4)

    pdf2 = PDF2()
    pdf2.fill_PDF2(fig5, fig10)

    pdf3 = PDF3()
    pdf3.fill_PDF3(fig6, fig7, fig8, fig9)

    name = os.path.splitext(os.path.basename(dict_annotation['name']))[0]
    output_path = os.path.join(_output_dir(cell_type, output_dir), f"{name}_summary.pdf")

    with PdfPages(output_path) as pdf:
        for page in [pdf1, pdf2, pdf3]:
            pdf.savefig(page.fig, dpi=300, bbox_inches="tight")
    for page in [pdf1, pdf2, pdf3]:
        plt.close(page.fig)

    print("saved:", output_path)
    return output_path

def generate_figures_GROUP(data_s,
                           subplots_n=None,
                           test="angle",
                           means='ROI',
                           protocols = [],
                           ylim= [-0.2,1.0],
                           subset_rois=None,
                           stat_test_props={},
                           color_trace='k',
                           png_dir=None,
                           png_prefix=None,
                           tuning_test_props=TUNING_TEST_PROPS,
                           contrasts=(0.5, 1.0),
                           label='WT',
                           tuning=True):
    """
    tuning            : False -> only figs 1-5 (with test='angle': the tuning figures are made
                        with utils_/tuning_methods.py instead, see orientation_sensitivity.py)
    subplots_n        : number of conditions in the bar plot (None = taken from the protocol)
    subset_rois       : None or one list of ROI indices per session
    stat_test_props   : test of the bar plot (fig 2)
    png_dir           : if given, the figures are also saved there as PNGs
                        (named <png_prefix or protocol>_<figure>.png)
    tuning_test_props : test of the orientation tuning (figs 6-8, test='angle' only)
    contrasts, label  : contrasts analysed for the tuning, and label of the tuning files
    """
    start_time = time.time()

    if protocols == []:
        protocols = _stim_protocols(data_s[0])
    subplots_n = _check_subplots_n(subplots_n, n_conditions(data_s[0], protocols[0]))

    fig_traces, _     = plot_dFoF_of_protocol(data_s=data_s, protocol=protocols[0], ylim=ylim, index=subset_rois, color_trace=color_trace)
    print(f"Fig 1 ok: {time.time() - start_time:.2f} seconds")

    fig_vdFoF, AX2  = pt.figure(axes = (1,1), ax_scale=(2, 1))
    plot_barplot_of_protocol(data_s,
                             AX2,
                             0,
                             protocols,
                             subplots_n,
                             subset_rois = subset_rois,
                             stat_test_props=stat_test_props,
                             color_bar=color_trace)

    fig_resp_vs_param, AX3 = pt.figure(axes = (1,1),figsize=(2,2), ax_scale=(2, 5))
    fig_resp_vs_param2, AX4 = pt.figure(axes = (1,1),figsize=(2,2), ax_scale=(2, 5))
    fig_resp_vs_param3, AX5 = pt.figure(axes = (1,1),figsize=(2,2), ax_scale=(2, 5))


    if protocols[0] == "2NaturalImages-8contrasts-15repeats":
        plot_resp_vs_param(data_s, p=protocols[0], AX=AX3, test = test, repetition_keys = ["repeat", "Image-ID"], means='ROI', param=2.0, param_type="Image-ID", subset_rois = subset_rois)
        plot_resp_vs_param(data_s, p=protocols[0], AX=AX4, test = test, repetition_keys = ["repeat", "Image-ID"], means='ROI', param=1.0, param_type="Image-ID", subset_rois = subset_rois)
        plot_resp_vs_param(data_s, p=protocols[0], AX=AX5, test = test, repetition_keys = ["repeat", "Image-ID"], means='ROI', param=None, param_type="Image-ID", subset_rois = subset_rois)

    elif protocols[0] == 'ff-gratings-2orientations-8contrasts-15repeats':
        plot_resp_vs_param(data_s, p=protocols[0], AX=AX3, test = test, repetition_keys = ["repeat", "angle"], means=means, param=90.0, param_type="angle", subset_rois = subset_rois)
        plot_resp_vs_param(data_s, p=protocols[0], AX=AX4, test = test, repetition_keys = ["repeat", "angle"], means=means, param=0.0, param_type="angle", subset_rois = subset_rois)
        plot_resp_vs_param(data_s, p=protocols[0], AX=AX5, test = test, repetition_keys = ["repeat", "angle"], means=means, param=None, param_type="angle", subset_rois = subset_rois)

    elif protocols[0] == 'ff-gratings-8orientation-2contrasts-15repeats':
        plot_resp_vs_param(data_s, p=protocols[0], AX=AX3, test = test, repetition_keys = ["repeat"], means=means, param=1.0, param_type="contrast", subset_rois = subset_rois)
        plot_resp_vs_param(data_s, p=protocols[0], AX=AX4, test = test, repetition_keys = ["repeat"], means=means, param=0.5, param_type="contrast", subset_rois = subset_rois)
        plot_resp_vs_param(data_s, p=protocols[0], AX=AX5, test = test, repetition_keys = ["repeat", "contrast"], means=means, param=None, param_type="contrast", subset_rois = subset_rois)

    elif protocols[0] == 'drifting-grating':
        plot_resp_vs_param(data_s, p=protocols[0], AX=AX3, test = test, repetition_keys = ["repeat", "angle"], means=means, param=None)

    figures = {'traces': fig_traces,
               'barplot': fig_vdFoF,
               'responsiveness': fig_resp_vs_param,
               'responsiveness2': fig_resp_vs_param2,
               'responsiveness3': fig_resp_vs_param3}
    print(f"Fig 2-3-4-5 ok: {time.time() - start_time:.2f} seconds")

    if test == 'contrast' or not tuning:
        _save_pngs(figures, png_dir, png_prefix or protocols[0])
        return tuple(figure_to_array(f) for f in figures.values())

    # orientation tuning (physion): the tunings are written to a new temporary folder
    # for this call only, then read back by the physion plot functions
    tunings_dir = tempfile.mkdtemp(prefix='tunings_')
    keys = compute_tunings2(data_s = data_s,
                            stat_test_props=tuning_test_props,
                            response_significance_threshold=0.05,
                            contrasts=contrasts,
                            label=label,
                            path=tunings_dir)
    keys = [k for _, k in sorted(zip(contrasts, keys), reverse=True)]   # highest contrast first

    fig_resp_per_param, AX6 = plot_responsiveness(keys,
                                    average_by='ROIs', #issue !!  #not average by subject
                                    path=tunings_dir,
                                    fig_args={'figsize':  (2,1.),
                                              'ax_scale': (1.,1.)})

    fig_selectivity, AX7 = plot_selectivity(keys,
                                 average_by='ROIs',
                                 #using='fit',
                                 path=tunings_dir)

    fig_tuning_curve, AX8 = plot_orientation_tuning_curve(keys,
                                              average_by='ROIs',
                                              path=tunings_dir)
    print(f"Fig 6-7-8 ok: {time.time() - start_time:.2f} seconds")

    figures.update({'tuning_responsiveness': fig_resp_per_param,
                    'selectivity': fig_selectivity,
                    'tuning_curve': fig_tuning_curve})
    _save_pngs(figures, png_dir, png_prefix or protocols[0])

    return tuple(figure_to_array(f) for f in figures.values())

def _save_pngs(figures, png_dir, prefix):
    if png_dir is None:
        return
    os.makedirs(png_dir, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(os.path.join(png_dir, f'{prefix}_{name}.png'), format='png', dpi=600, transparent=True)
    print("PNGs saved in:", png_dir)

def create_group_PDF(fig1, fig2, fig3, fig4, fig5, fig6=None, fig7=None, fig8=None,
                     cell_type='', test='angle', output_dir=None, name='GROUP_summary'):
    """
    Saves the group summary. Returns the PDF path.
    output_dir : None = OUTPUT_ROOT/<cell_type>/Summary_PDF
    name       : file name without extension (give different names to keep several summaries)
    """
    if test == "angle":
        pdf1 = PDF_ori_tuning() #PDF_angle_contrast()
        pdf1.fill_PDF(fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8)
    elif test == "contrast":
        pdf1 = PDF_contrast_sensitivity()
        pdf1.fill_PDF(fig1, fig2, fig3, fig4, fig5)
    else:
        raise ValueError(f"test should be 'angle' or 'contrast', not {test!r}")

    output_path = os.path.join(_output_dir(cell_type, output_dir), f"{name}.pdf")
    with PdfPages(output_path) as pdf:
        pdf.savefig(pdf1.fig, dpi=300, bbox_inches="tight")

    print("saved:", output_path)
    return output_path

def _tuning(data, stat_test_props, response_significance_threshold, contrast):
    protocol_name=[p for p in data.protocols if 'ff-gratings' in p][0]
    Episodes = EpisodeData(data,
                           quantities=['dFoF'],
                           protocol_name=protocol_name,
                           verbose=False)
    Tuning = compute_tuning_response_per_cells(data,
                                               Episodes,
                                               quantity='dFoF',
                                               stat_test_props=stat_test_props,
                                               response_significance_threshold = response_significance_threshold,
                                               contrast=contrast)
    Tuning['nROIs_original'] = data.original_nROIs
    Tuning['nROIs_final'] = data.nROIs
    Tuning['nROIs_responsive'] = np.sum(Tuning['significant_ROIs'])
    Tuning['subject'] = data.nwbfile.subject.subject_id
    return Tuning

def _save_tunings(Tunings, path, label, contrast):
    key = '%s_contrast-%.1f' % (label, contrast)
    np.save(os.path.join(path, 'Tunings_%s.npy' % key), Tunings)
    return key

def compute_tunings(files, stat_test_props, response_significance_threshold,
                    contrasts=(0.5, 1.0), label='WT', path=None):
    """
    Same as compute_tunings2 but loads the files.
    path : None = the system temporary folder (tempfile.gettempdir())
    Returns the keys ('<label>_contrast-<c>') to give to the physion plot functions.
    """
    path = tempfile.gettempdir() if path is None else path
    keys = []
    for contrast in contrasts:
        Tunings = []
        for f in files:
            print(' - analyzing file: %s  [...] ' % f)
            data = Data(f, verbose=False)
            data.build_dFoF(neuropil_correction_factor=0.9,
                            percentile=10.,
                            verbose=False)
            Tunings.append(_tuning(data, stat_test_props, response_significance_threshold, contrast))
        keys.append(_save_tunings(Tunings, path, label, contrast))
    return keys

def compute_tunings2(data_s, stat_test_props, response_significance_threshold,
                     contrasts=(0.5, 1.0), label='WT', path=None):
    """
    Orientation tuning of every session, one file per contrast: <path>/Tunings_<label>_contrast-<c>.npy
    path : None = the system temporary folder (tempfile.gettempdir())
    Returns the keys ('<label>_contrast-<c>') to give to the physion plot functions.
    """
    path = tempfile.gettempdir() if path is None else path
    keys = []
    for contrast in contrasts:
        Tunings = [_tuning(data, stat_test_props, response_significance_threshold, contrast)
                   for data in data_s]
        keys.append(_save_tunings(Tunings, path, label, contrast))
    return keys
