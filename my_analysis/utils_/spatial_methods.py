"""
SPATIAL ORGANISATION OF THE RESPONSES: does the response of a ROI depend on where it is in the FOV?

Positions
    roi_positions(data)      : ROI centers in um, within their imaging plane
                               (multi-plane recordings are tiled 512x512 px in suite2p images,
                                the tile offset is removed; ROI i = data.valid_roiIndices[i])
    fov_groups(data_s)       : one group per session x plane (distances only make sense there)

Tests (always within plane, shuffles within plane)
    neighbour_test           : fraction of the k nearest neighbours of each category
                               (Positive->Positive, Negative->Negative, Positive->Negative)
                               vs category labels shuffled within each plane
    distance_profile         : mean pair value vs distance between the two ROIs,
                               vs ROI positions shuffled within each plane
        pair values (one nROIs x nROIs matrix per session):
        response_value_pairs : product of the z-scored responses to one stimulus
        signal_correlation   : correlation of the responses across all stimulus conditions
        noise_correlation    : correlation of the trial-to-trial fluctuations of the responses
                               (condition mean removed, optionally running regressed out)
                               -> lateral inhibition would give NEGATIVE values at short distance
        spontaneous_correlation : correlation of the dF/F during the grey screen
        neuropil control (noise / spontaneous): quantity='neuropil' -> the same on the neuropil
            traces (contamination would decay alike), regress_neuropil=True -> each ROI's own
            neuropil regressed out (what remains is more likely shared input)
        build_dFoF_neuropil_regressed: the same for the response table / neighbour test

Depth (multi-plane sessions, plane 0 = most superficial; the plane spacing is not in the NWB)
    depth_test               : fraction of Positive / Negative ROIs and response value vs plane,
                               slope per session, plane labels shuffled within session
    roi_quality              : brightness and dF/F noise per ROI (control: deep planes dimmer?)

Plots
    plot_category_maps, plot_neighbour_test, plot_distance_profiles, plot_depth,
    plot_depth_quality

Pairs closer than MIN_DISTANCE are excluded by default: neuropil contamination, overlapping
ROIs and cells split in two by the segmentation make very close ROIs look alike
"""
import os, sys, re, pickle, itertools
import numpy as np
from scipy.spatial.distance import pdist, squareform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(HERE, '..', '..', 'physion', 'src'), os.path.join(HERE, '..')]
from physion.utils import plot_tools as pt
from physion.dataviz.imaging import find_full_roi_coords

import utils_.Responsiveness_methods as RM
from utils_.Responsiveness_methods import load_episodes, stars
from utils_.protocol_names import protocol_name, short_name
from utils_.dynamics_methods import categories, CATEGORY_COLORS

PLANE_SIZE_PX = 512    # size of one plane in the tiled suite2p images
MIN_DISTANCE = 20.     # um, pairs / neighbours closer than that are excluded
BINS = [0, 50, 100, 200, 400, 800] # um
K_NEIGHBOURS = 3
COLORS = dict(zip(['Negative', 'NS', 'Positive'], CATEGORY_COLORS))


#################################################################################
# POSITIONS
#################################################################################

def pixel_size(data):
    """ um per pixel, from the microscope metadata stored in the NWB (NaN if not found) """
    try:
        descr = data.nwbfile.acquisition['CaImaging-TimeSeries'].imaging_plane.device.name
        m = re.search(r"micronsPerPixel'\s*[=:]\s*\{\s*'XAxis'\s*[=:]\s*'([0-9.]+)", descr)
        return float(m.group(1))
    except (KeyError, AttributeError):
        return np.nan


def roi_positions(data, plane_size_px=PLANE_SIZE_PX):
    """
    centers of the valid ROIs (the ROIs of data.dFoF)

    returns a dict:
        'xy'    : array (nROIs, 2), x, y in um within the plane (in px if no pixel size)
        'xy_px' : array (nROIs, 2), x, y in px in the (tiled) suite2p images
        'plane' : array (nROIs)
        'um_per_px'
    """
    xy_px = np.array([[np.mean(c) for c in find_full_roi_coords(data, roi)]
                      for roi in data.valid_roiIndices]).reshape(-1, 2)
    plane = np.asarray(data.planeID)
    if len(np.unique(plane))>1:
        local = xy_px % plane_size_px
    else:
        local = xy_px
    um = pixel_size(data)
    if not np.isfinite(um):
        print(' [!!] no pixel size in %s -> distances in pixels' % getattr(data, 'filename', ''))
        um = 1.
    return dict(xy=local*um, xy_px=xy_px, plane=plane, um_per_px=um)


def fov_groups(data_s, positions=None):
    """
    one group per session x plane:
        dict(session, plane, rois (indices in the session), rows (rows of the response table),
             xy (um))
    """
    if positions is None:
        positions = [roi_positions(data) for data in data_s]
    offsets = np.concatenate([[0], np.cumsum([d.nROIs for d in data_s])])
    groups = []
    for s, pos in enumerate(positions):
        for p in np.unique(pos['plane']):
            rois = np.flatnonzero(pos['plane']==p)
            groups.append(dict(session=s, plane=p, rois=rois, rows=offsets[s]+rois,
                               xy=pos['xy'][rois]))
    return groups


def _distances(xy):
    return squareform(pdist(xy))


#################################################################################
# CATEGORIES OF THE NEIGHBOURS
#################################################################################

PAIRS = [('Positive', 'Positive'), ('Negative', 'Negative'), ('Positive', 'Negative')]

def _neighbour_counts(labels, neighbours):
    """ counts[i_pair] = (number of b neighbours of a ROIs, number of neighbours of a ROIs) """
    counts = np.zeros((len(PAIRS), 2))
    for i, (a, b) in enumerate(PAIRS):
        m = labels==a
        counts[i] = (labels[neighbours[m]]==b).sum(), neighbours[m].size
    return counts


def neighbour_test(table, groups, columns=None, state='all', split=False,
                   k=K_NEIGHBOURS, min_distance=MIN_DISTANCE, n_shuffles=1000, seed=0):
    """
    for each column of the table (protocol or condition) and each pair of categories (a, b):
        fraction of the k nearest neighbours of the "a" ROIs that are "b" (same plane,
        neighbours closer than min_distance ignored), vs labels shuffled within each plane

    clusters        -> Positive->Positive, Negative->Negative above chance
    winner-take-all / lateral inhibition between responsive cells
                    -> Positive->Negative above chance

    returns a list (columns) of dicts:
        'column', 'name', 'n' (tested ROIs), 'fraction' {category: fraction of the ROIs},
        'pairs' (list of "a->b"), 'observed' (nPairs), 'null' (n_shuffles, nPairs), 'p' (nPairs)
    """
    rng = np.random.default_rng(seed)
    cat = categories(table, state=state, split=split)
    cols = table['split' if split else 'pooled']['columns']
    if columns is None:
        columns = range(len(cols))
    results = []
    for c in columns:
        obs, null = np.zeros((len(PAIRS), 2)), np.zeros((n_shuffles, len(PAIRS), 2))
        tested = []
        for g in groups:
            labels = cat[g['rows'], c]
            ok = labels!=None
            if ok.sum()<k+2:
                continue
            labels = labels[ok].astype(str)
            tested.append(labels)
            D = _distances(g['xy'][ok])
            D[D<min_distance] = np.inf # (also the ROI itself)
            neighbours = np.argsort(D, axis=1)[:, :k]
            obs += _neighbour_counts(labels, neighbours)
            for i in range(n_shuffles):
                null[i] += _neighbour_counts(rng.permutation(labels), neighbours)
        observed = obs[:, 0]/np.maximum(obs[:, 1], 1)
        null = null[:, :, 0]/np.maximum(null[:, :, 1], 1)
        mean = null.mean(axis=0)
        p = (np.sum(np.abs(null-mean)>=np.abs(observed-mean), axis=0)+1)/(n_shuffles+1)
        tested = np.concatenate(tested) if len(tested) else np.array([])
        results.append(dict(column=c, name=_column_name(cols[c]), n=len(tested),
                            fraction={x: np.mean(tested==x) if len(tested) else np.nan
                                      for x in COLORS},
                            pairs=['%s->%s' % (a[:3], b[:3]) for a, b in PAIRS],
                            observed=observed, null=null, p=p))
    return results


def _column_name(col):
    return '%s%s' % (short_name(col['protocol']), ' | '+col['label'] if col['label'] else '')


#################################################################################
# PAIR VALUES (one nROIs x nROIs matrix per session)
#################################################################################

def response_value_pairs(table, groups, column, state='all', split=False):
    """ product of the responses to one stimulus, z-scored within each plane (NaN: not tested) """
    nROIs = np.bincount(table['rois'][:, 0])
    value = table['split' if split else 'pooled']['value'][state][:, column]
    M = [np.full((n, n), np.nan) for n in nROIs]
    for g in groups:
        v = value[g['rows']]
        if np.sum(np.isfinite(v))<3 or np.nanstd(v)==0:
            continue
        z = (v-np.nanmean(v))/np.nanstd(v)
        M[g['session']][np.ix_(g['rois'], g['rois'])] = np.outer(z, z)
    return M


def _corr(X):
    """ correlation between the columns of X (nSamples, nROIs), NaN for constant columns """
    X = X-X.mean(axis=0)
    norm = np.sqrt((X**2).sum(axis=0))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (X.T@X)/np.outer(norm, norm)


def signal_correlation(table, state='all', split=True, min_conditions=5):
    """ correlation of the responses of the two ROIs across the stimulus conditions """
    value = table['split' if split else 'pooled']['value'][state]
    M = []
    for s in np.unique(table['rois'][:, 0]):
        V = value[table['rois'][:, 0]==s]
        cols = np.all(np.isfinite(V), axis=0)
        M.append(_corr(V[:, cols].T) if cols.sum()>=min_conditions else
                 np.full((len(V), len(V)), np.nan))
    return M


def trial_residuals(ep, quantity='dFoF', t_window=RM.T_WINDOW):
    """
    response of every episode (mean of the response window - mean of the baseline window),
        minus the mean response to the same stimulus condition

    returns residuals (nEpisodes, nROIs), running residuals (nEpisodes) or None
        (episodes of conditions with < 2 repeats: NaN)
    """
    props = RM.stat_test_props(ep, t_window=t_window)
    resp = np.asarray(getattr(ep, quantity))
    r = resp[:, :, ep.compute_interval_cond(props['interval_post'])].mean(-1)-\
        resp[:, :, ep.compute_interval_cond(props['interval_pre'])].mean(-1)
    run = None
    if hasattr(ep, 'running'):
        run = np.asarray(ep.running)[:, ep.compute_interval_cond(props['interval_post'])].mean(-1)
    keys = [k for k in ep.varied_parameters if k!='repeat']
    res, run_res = np.full(r.shape, np.nan), (None if run is None else np.full(len(r), np.nan))
    for combo in (itertools.product(*[ep.varied_parameters[k] for k in keys]) if keys else [()]):
        cond = ep.find_episode_cond(key=keys, value=list(combo)) if keys else\
                np.ones(len(r), dtype=bool)
        if cond.sum()>=2:
            res[cond] = r[cond]-r[cond].mean(axis=0)
            if run is not None:
                run_res[cond] = run[cond]-run[cond].mean()
    return res, run_res


def _regress_out(X, y):
    """ X (nSamples, nROIs) minus its linear dependence on y (nSamples) """
    y = y-y.mean()
    if np.sum(y**2)==0:
        return X
    return X-np.outer(y, (y@(X-X.mean(axis=0)))/np.sum(y**2))


def _regress_out_each(X, Y):
    """ each column of X (nSamples, nROIs) minus its linear dependence on the same column of Y """
    Xc, Yc = X-X.mean(axis=0), Y-Y.mean(axis=0)
    norm = np.sum(Yc**2, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        beta = np.where(norm>0, np.sum(Xc*Yc, axis=0)/norm, 0.)
    return X-Yc*beta


def build_dFoF_neuropil_regressed(data, name='dFoF_npreg', method_for_F0='sliding_percentile',
                                  percentile=10., sliding_window=300.):
    """
    control: dF/F of each ROI minus its linear dependence on the dF/F of its own neuropil
        (neuropil F0 computed like the ROIs' one, regression over the whole recording,
         mean kept) -> data.<name> and data.t_<name>, usable as an episode quantity
        (e.g. response_table(..., quantity=name))
    (needs data.dFoF and data.neuropil of the same ROIs: after build_dFoF)
    """
    from physion.imaging.Calcium import compute_F0
    dt = data.t_dFoF[1]-data.t_dFoF[0]
    F0 = compute_F0(data.neuropil, dt, method=method_for_F0, percentile=percentile,
                    sliding_window=sliding_window)
    np_dFoF = (data.neuropil-F0)/F0
    setattr(data, name, _regress_out_each(data.dFoF.T, np_dFoF.T).T)
    setattr(data, 't_%s' % name, data.t_dFoF)
    return getattr(data, name)


def _cache(cache_file, key, compute, verbose=True):
    if cache_file is not None and os.path.isfile(cache_file):
        with open(cache_file, 'rb') as f:
            cached = pickle.load(f)
        if cached.get('key')==key:
            if verbose:
                print(' read from "%s"' % cache_file)
            return cached['value']
    value = compute()
    if cache_file is not None:
        os.makedirs(os.path.dirname(os.path.abspath(cache_file)), exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump(dict(key=key, value=value), f)
        if verbose:
            print(' saved in "%s"' % cache_file)
    return value


def noise_correlation(data_s, protocols, quantity='dFoF', regress_running=True,
                      regress_neuropil=False, cache_file=None, verbose=True):
    """
    correlation of the trial-to-trial fluctuations of the responses of the two ROIs
        (residuals of trial_residuals, all the episodes of all the protocols)

    quantity: 'dFoF', or 'neuropil' (control: do the neuropil signals around the ROIs show the
        same dependence on distance?)
    regress_running: remove the part of the fluctuations explained by the running speed
        (running modulates most L1 interneurons together -> positive correlations everywhere)
    regress_neuropil: remove from the fluctuations of each ROI the part explained by the
        fluctuations of its own neuropil (control: what remains without the contamination)
    """
    key = dict(files=[str(getattr(d, 'filename', i)) for i, d in enumerate(data_s)],
               protocols=list(protocols), quantity=quantity, regress_running=regress_running,
               T_WINDOW=RM.T_WINDOW, PRESTIM=RM.PRESTIM)
    if regress_neuropil:   # (only in the key when used: older caches stay valid)
        key['regress_neuropil'] = True
    def compute():
        M = []
        for s, data in enumerate(data_s):
            R, RUN, NP = [], [], []
            for p in protocols:
                try:
                    ep = load_episodes(data, p, quantities=[quantity, 'running']+
                                       (['neuropil'] if regress_neuropil else []))
                except ValueError:
                    continue
                res, run = trial_residuals(ep, quantity=quantity)
                R.append(res)
                RUN.append(run if run is not None else np.full(len(res), np.nan))
                if regress_neuropil:
                    NP.append(trial_residuals(ep, quantity='neuropil')[0])
            if len(R)==0:
                M.append(np.full((data.nROIs, data.nROIs), np.nan))
                continue
            R, RUN = np.concatenate(R), np.concatenate(RUN)
            ok = np.all(np.isfinite(R), axis=1)
            if regress_neuropil:
                NP = np.concatenate(NP)
                ok &= np.all(np.isfinite(NP), axis=1)
                R[ok] = _regress_out_each(R[ok], NP[ok])
            if regress_running and np.all(np.isfinite(RUN[ok])):
                R[ok] = _regress_out(R[ok], RUN[ok])
            M.append(_corr(R[ok]))
            if verbose:
                print(' session %i: %i episodes' % (s, ok.sum()))
        return M
    return _cache(cache_file, key, compute, verbose=verbose)


def spontaneous_correlation(data_s, protocol='grey-20min', bin_s=1., regress_running=True,
                            quantity='dFoF', regress_neuropil=False):
    """
    correlation of the dF/F of the two ROIs during the "protocol" episodes (grey screen),
        in bins of bin_s seconds

    quantity: 'dFoF', or 'neuropil' (control, see noise_correlation)
    regress_neuropil: each ROI's own neuropil regressed out of its trace (control)
    """
    M = []
    for data in data_s:
        try:
            pid = list(data.protocols).index(protocol_name(data, protocol))
        except ValueError:
            print(' [!!] no "%s" in %s' % (protocol, getattr(data, 'filename', '')))
            M.append(np.full((data.nROIs, data.nROIs), np.nan))
            continue
        stim = data.nwbfile.stimulus
        cond = stim['protocol_id'].data[:]==pid
        starts = stim['time_start_realigned'].data[:][cond]
        stops = starts+stim['time_duration'].data[:][cond]
        t = data.t_dFoF
        if regress_running and not hasattr(data, 'running'):
            data.build_running()
        X, NP, RUN = [], [], []
        for t1, t2 in zip(starts, stops):
            edges = np.arange(t1, t2+bin_s/2, bin_s)
            idx = np.digitize(t, edges)-1
            inside = (idx>=0) & (idx<len(edges)-1)
            n = np.bincount(idx[inside], minlength=len(edges)-1)
            binned = lambda traces: np.array([np.bincount(idx[inside], weights=d[inside],
                                                          minlength=len(edges)-1)
                                              for d in traces]).T/np.maximum(n, 1)[:, None]
            X.append(binned(getattr(data, quantity)))     # (same time sampling as dFoF)
            if regress_neuropil:
                NP.append(binned(data.neuropil))
            if regress_running:
                RUN.append(np.interp(0.5*(edges[1:]+edges[:-1]), data.t_running, data.running))
        X = np.concatenate(X)
        if regress_neuropil:
            X = _regress_out_each(X, np.concatenate(NP))
        if regress_running:
            X = _regress_out(X, np.concatenate(RUN))
        M.append(_corr(X))
    return M


#################################################################################
# PAIR VALUE vs DISTANCE
#################################################################################

def distance_profile(matrices, groups, bins=BINS, min_distance=MIN_DISTANCE,
                     n_shuffles=200, seed=0):
    """
    mean pair value in each distance bin (pairs of the same plane, closer pairs excluded),
        vs ROI positions shuffled within each plane

    returns a dict: 'bins', 'mean' (nBins), 'null' (n_shuffles, nBins), 'p' (nBins),
        'n_pairs' (nBins), 'near_minus_far' (first bin - last bin), 'p_near_minus_far'
    """
    rng = np.random.default_rng(seed)
    bins = np.asarray(bins, dtype=float)
    nb = len(bins)-1
    acc, null = np.zeros((nb, 2)), np.zeros((n_shuffles, nb, 2))
    for g in groups:
        C = matrices[g['session']][np.ix_(g['rois'], g['rois'])]
        n = len(g['rois'])
        if n<3 or np.all(np.isnan(C)):
            continue
        iu = np.triu_indices(n, 1)
        d = _distances(g['xy'])[iu]
        b = np.digitize(d, bins)-1
        b[(d<min_distance) | (b>=nb)] = -1
        def add(store, values):
            ok = (b>=0) & np.isfinite(values)
            store[:, 0] += np.bincount(b[ok], weights=values[ok], minlength=nb)
            store[:, 1] += np.bincount(b[ok], minlength=nb)
        add(acc, C[iu])
        for i in range(n_shuffles):
            perm = rng.permutation(n)
            add(null[i], C[np.ix_(perm, perm)][iu])
    with np.errstate(invalid='ignore'):
        mean = acc[:, 0]/acc[:, 1]
        null = null[:, :, 0]/null[:, :, 1]
    mu = np.nanmean(null, axis=0)
    p = (np.sum(np.abs(null-mu)>=np.abs(mean-mu), axis=0)+1)/(n_shuffles+1)
    diff, null_diff = mean[0]-mean[-1], null[:, 0]-null[:, -1]
    p_diff = (np.sum(np.abs(null_diff-np.nanmean(null_diff))>=
                     np.abs(diff-np.nanmean(null_diff)))+1)/(n_shuffles+1)
    return dict(bins=bins, mean=mean, null=null, p=p, n_pairs=acc[:, 1].astype(int),
                near_minus_far=diff, p_near_minus_far=p_diff, min_distance=min_distance)


#################################################################################
# DEPTH (multi-plane sessions: plane 0 = most superficial)
#################################################################################

def roi_quality(data):
    """
    per valid ROI: 'F' (mean raw fluorescence, brightness) and
        'noise' (std of the dF/F frame-to-frame fluctuations, robust estimate)
    -> deeper planes are often dimmer and noisier: fewer significant ROIs without
       any biological difference
    """
    noise = 1.4826*np.median(np.abs(np.diff(data.dFoF, axis=1)), axis=1)/np.sqrt(2)
    return dict(F=np.asarray(data.rawFluo).mean(axis=1), noise=noise)


def _session_slopes(y, plane, sessions):
    """ per session: slope of the per-plane mean of y vs plane index (NaN if < 3 planes) """
    slopes = []
    for s in np.unique(sessions):
        m = sessions==s
        planes = np.unique(plane[m])
        means = np.array([np.nanmean(y[m][plane[m]==p]) for p in planes])
        ok = np.isfinite(means)
        slopes.append(np.polyfit(planes[ok], means[ok], 1)[0] if ok.sum()>=3 else np.nan)
    return np.array(slopes)


def depth_test(table, positions, columns=None, state='all', split=False, quality=None,
               n_shuffles=1000, seed=0):
    """
    responsiveness vs plane, multi-plane sessions only

    for each column (protocol): per session and plane, fraction of Positive / Negative ROIs
        and mean response value; trend = slope vs plane index, averaged over sessions
        (positive slope: more in the deep planes)
        chance: plane labels shuffled between the ROIs of each session
    quality: optional list (sessions) of roi_quality outputs, tested the same way

    returns dict:
        'sessions' (multi-plane session indices), 'planes'
        'results': list (columns) of dict(name, per_plane {quantity: (nSessions, nPlanes)},
                   slope {quantity: mean slope}, p {quantity}, n_up {quantity}: sessions with
                   a positive slope)
        'quality': same for the quality measures (if given)
    """
    rng = np.random.default_rng(seed)
    multi = [s for s, pos in enumerate(positions) if len(np.unique(pos['plane']))>1]
    planes = np.unique(np.concatenate([positions[s]['plane'] for s in multi]))
    rows = np.concatenate([np.flatnonzero(table['rois'][:, 0]==s) for s in multi])
    sessions = table['rois'][rows, 0]
    plane = np.concatenate([positions[s]['plane'] for s in multi])
    cat = categories(table, state=state, split=split)[rows]
    t = table['split' if split else 'pooled']
    cols = t['columns']
    if columns is None:
        columns = range(len(cols))

    def analyse(quantities, name):
        per_plane = {q: np.array([[np.nanmean(y[(sessions==s) & (plane==p)])
                                   if np.any((sessions==s) & (plane==p)) else np.nan
                                   for p in planes] for s in multi])
                     for q, y in quantities.items()}
        slope, p_val, n_up = {}, {}, {}
        for q, y in quantities.items():
            obs = _session_slopes(y, plane, sessions)
            null = np.zeros(n_shuffles)
            for i in range(n_shuffles):
                shuffled = plane.copy()
                for s in multi:
                    m = sessions==s
                    shuffled[m] = rng.permutation(plane[m])
                null[i] = np.nanmean(_session_slopes(y, shuffled, sessions))
            slope[q] = np.nanmean(obs)
            p_val[q] = (np.sum(np.abs(null)>=np.abs(slope[q]))+1)/(n_shuffles+1)
            n_up[q] = '%i/%i' % (np.sum(obs>0), np.sum(np.isfinite(obs)))
        return dict(name=name, per_plane=per_plane, slope=slope, p=p_val, n_up=n_up)

    results = []
    for c in columns:
        tested = cat[:, c]!=None
        quantities = {'Positive': np.where(tested, cat[:, c]=='Positive', np.nan),
                      'Negative': np.where(tested, cat[:, c]=='Negative', np.nan),
                      'value': t['value'][state][rows, c]}
        results.append(analyse(quantities, _column_name(cols[c])))
    out = dict(sessions=multi, planes=planes, results=results)
    if quality is not None:
        out['quality'] = analyse({q: np.concatenate([quality[s][q] for s in multi])
                                  for q in ['F', 'noise']}, 'quality')
        out['n_rois'] = np.array([[np.sum((sessions==s) & (plane==p)) for p in planes]
                                  for s in multi])
    return out


#################################################################################
# PLOTS
#################################################################################

def _plane_image(data, plane, tile, key='meanImg'):
    """ image of one plane (cropped from the tiled image if needed), None if not found """
    try:
        ophys = data.nwbfile.processing['ophys'].data_interfaces
        name = 'Backgrounds_%i' % plane if 'Backgrounds_%i' % plane in ophys else 'Backgrounds_0'
        img = np.asarray(ophys[name].images[key][:])
    except KeyError:
        return None
    if max(img.shape)>PLANE_SIZE_PX and len(np.unique(data.planeID))>1:
        x0, y0 = (tile*PLANE_SIZE_PX).astype(int)
        img = img[y0:y0+PLANE_SIZE_PX, x0:x0+PLANE_SIZE_PX]
    return img


def plot_category_maps(data, table, session, protocols, state='all', positions=None,
                       NL=3, scale_bar=100., roi_size=6):
    """
    one row per plane, one column per protocol: ROIs colored by category
        (red: positive, blue: negative, grey: not significant, x: not tested)
    """
    if positions is None:
        positions = roi_positions(data)
    rows = np.flatnonzero(table['rois'][:, 0]==session)
    cat = categories(table, state=state)[rows]
    cols = [[j for j, c in enumerate(table['pooled']['columns'])
             if short_name(c['protocol'])==short_name(p)][0] for p in protocols]
    planes = np.unique(positions['plane'])
    fig, AX = pt.figure(axes=(len(protocols), len(planes)), ax_scale=(1.3, 1.3),
                        wspace=0.15, hspace=0.3, top=1.5)
    AX = np.array(AX, dtype=object).reshape(len(planes), len(protocols))
    um = positions['um_per_px']
    for i, plane in enumerate(planes):
        rois = np.flatnonzero(positions['plane']==plane)
        tile = np.floor(positions['xy_px'][rois[0]]/PLANE_SIZE_PX) if len(planes)>1 else np.zeros(2)
        img = _plane_image(data, plane, tile)
        for j, (p, c) in enumerate(zip(protocols, cols)):
            ax = AX[i][j]
            if img is not None:
                img_ = np.power((img-img.min())/(img.max()-img.min()), 1/NL)
                ax.imshow(img_, cmap=pt.get_linear_colormap('k', 'tab:green'), origin='lower',
                          extent=(0, img.shape[1]*um, 0, img.shape[0]*um), vmin=0, vmax=1)
            xy = positions['xy'][rois]
            for x in ['NS', 'Negative', 'Positive']:
                m = cat[rois, c]==x
                ax.scatter(*xy[m].T, s=roi_size, color=COLORS[x], lw=0)
            m = cat[rois, c]==None
            ax.scatter(*xy[m].T, s=roi_size, color='w', marker='x', lw=0.5)
            ax.plot([5, 5+scale_bar], [5, 5], 'w-', lw=1)
            ax.axis('off'); ax.set_aspect('equal')
            if i==0:
                ax.set_title(short_name(p), fontsize=7)
        AX[i][0].annotate('plane %i' % plane, (-0.05, 0.5), xycoords='axes fraction',
                          rotation=90, ha='right', va='center', fontsize=7)
    fig.suptitle('%s   (bar: %i um)' % (os.path.basename(str(getattr(data, 'filename', ''))),
                                         scale_bar), fontsize=8)
    return fig, AX


def plot_neighbour_test(results):
    """ observed fraction (dots) vs shuffled 5-95% range (bars), per protocol and pair type """
    pairs = results[0]['pairs']
    fig, AX = pt.figure(axes=(len(pairs), 1), ax_scale=(1.2, 0.25*len(results)+0.3),
                        wspace=0.6, left=3)
    for i, ax in enumerate(AX):
        for j, r in enumerate(results):
            lo, hi = np.percentile(r['null'][:, i], [5, 95])
            ax.plot([lo, hi], [j, j], '-', color='lightgray', lw=4)
            ax.plot(r['null'][:, i].mean(), j, '|', color='gray', ms=6)
            ax.plot(r['observed'][i], j, 'o', color='k', ms=3)
            ax.annotate(stars(r['p'][i]), (1.0, j), xycoords=('axes fraction', 'data'),
                        va='center', fontsize=7)
        pt.set_plot(ax, ['bottom'] if i else ['bottom', 'left'],
                    yticks=range(len(results)),
                    yticks_labels=['%s (n=%i)' % (r['name'], r['n']) for r in results] if i==0
                    else [], xlabel='fraction of\nneighbours', fontsize=7)
        ax.set_ylim([len(results)-0.5, -0.5])
        ax.set_title(pairs[i], fontsize=7)
    return fig, AX


def plot_depth(depth, quantities=('Positive', 'Negative')):
    """
    one panel per protocol: fraction of Positive (red) / Negative (blue) ROIs vs plane,
        thin lines: sessions, thick: mean; title: mean slope per plane and permutation p
    """
    results = depth['results']
    colors = {'Positive': COLORS['Positive'], 'Negative': COLORS['Negative'], 'value': 'k'}
    fig, AX = pt.figure(axes=(len(results), 1), ax_scale=(1.1, 1.), wspace=1.0, top=2.5)
    AX = np.atleast_1d(AX)
    x = depth['planes']
    for ax, r in zip(AX, results):
        title = r['name'].replace('Natural-Images-4-repeats', 'Natural-Images')
        for q in quantities:
            Y = r['per_plane'][q]
            for y in Y:
                ax.plot(x, y, '-', color=colors[q], lw=0.3, alpha=0.5)
            ax.plot(x, np.nanmean(Y, axis=0), 'o-', color=colors[q], lw=1.5, ms=3)
            title += '\n%s %+.3f %s, %s up' % (q[:3], r['slope'][q],
                                               stars(r['p'][q]) or 'n.s.', r['n_up'][q])
        pt.set_plot(ax, xlabel='plane\n(0: superficial)',
                    ylabel=('fraction of ROIs' if 'value' not in quantities else 'response')
                    if ax is AX[0] else '', xticks=x, fontsize=7)
        ax.set_title(title, fontsize=6)
    return fig, AX


def plot_depth_quality(depth):
    """ number of ROIs, brightness (raw F) and dF/F noise vs plane (thin: sessions, thick: mean) """
    Q = depth['quality']
    x = depth['planes']
    panels = [('ROIs', depth['n_rois'], None)]+\
             [(q, Q['per_plane'][q], 'slope %+.3g %s\n%s up' % (Q['slope'][q],
                                                                stars(Q['p'][q]) or 'n.s.',
                                                                Q['n_up'][q]))
              for q in ['F', 'noise']]
    fig, AX = pt.figure(axes=(3, 1), ax_scale=(1., 1.), wspace=1.2, top=2.)
    for ax, (name, Y, title) in zip(AX, panels):
        for y in Y:
            ax.plot(x, y, '-', color='gray', lw=0.3)
        ax.plot(x, np.nanmean(Y, axis=0), 'ko-', lw=1.5, ms=3)
        pt.set_plot(ax, xlabel='plane', ylabel=name, xticks=x, fontsize=7)
        if title:
            ax.set_title(title, fontsize=6)
    return fig, AX


def plot_distance_profiles(profiles, ylabel='pair value'):
    """ profiles: {name: distance_profile output}, one panel each, shuffled 5-95% range in grey """
    fig, AX = pt.figure(axes=(len(profiles), 1), ax_scale=(1., 1.), wspace=0.8)
    AX = np.atleast_1d(AX)
    for ax, (name, P) in zip(AX, profiles.items()):
        b = P['bins']
        x = 0.5*(np.maximum(b[:-1], P['min_distance'])+b[1:])
        lo, hi = np.nanpercentile(P['null'], [5, 95], axis=0)
        ax.fill_between(x, lo, hi, color='lightgray', lw=0)
        ax.plot(x, P['mean'], 'ko-', ms=3, lw=1)
        for xi, yi, p in zip(x, P['mean'], P['p']):
            ax.annotate(stars(p), (xi, yi), ha='center', va='bottom', fontsize=6)
        ax.axhline(0, color='k', lw=0.3, ls=':')
        pt.set_plot(ax, xlabel='distance (um)', ylabel=ylabel if ax is AX[0] else '',
                    xscale='log', xticks=[30, 100, 300], xticks_labels=['30', '100', '300'],
                    fontsize=7)
        ax.set_title('%s\nnear-far=%+.2f %s' % (name, P['near_minus_far'],
                                                stars(P['p_near_minus_far']) or 'n.s.'),
                     fontsize=7)
    return fig, AX
