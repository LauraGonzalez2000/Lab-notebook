r"""
add the images of the legacy "natural_image" protocols, keys "protocol_id-%i-Image-ID-%i":

    - to RECORDING FOLDERS (visual-stim.npy, as the acquisition does for new recordings)
        -> recommended: kept in every NWB file built (or rebuilt) from the folder afterwards
           (the original file is kept as "visual-stim-original.npy")
    - to NWB files (stimulus templates "visual-stim-images", as nwb.py does)
        -> lost when the NWB file is rebuilt

images: old pipeline (before 2026-10-28): load -> fit to screen -> histogram normalization
        Image-ID k <- "<k+offset>.png" of FOLDER (ICM NI_bank: ID1 = 2.png = daisies)

usage: python my_analysis/utils_/legacy_natural_images/add_legacy_images.py <folder | nwb>... [--folder F] [--offset 1] [--write]
       (without --write: dry run; folders/files already containing images are skipped)
       a folder is searched for recording folders (containing protocol.json and visual-stim.npy), e.g.:
           python my_analysis/utils_/legacy_natural_images/add_legacy_images.py "C:\Users\laura.gonzalez\DATA\In_Vivo_experiments\Vision-survey\NDNF-FLIP-NR1-FLOX\Processed" --write

old_preprocess.py: the image functions of physion before commit 110070f (2026-10-28)
"""
import os, sys, re, ast, json, shutil, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "physion", "src")) # physion src code
from old_preprocess import load, adapt_to_screen_resolution, img_after_hist_normalization
import pynwb
from physion.visual_stim.screens import SCREENS
from physion.visual_stim.build import VISUAL_STIM_IMAGES, image_key, is_image_key

LEGACY = ['natural-image', 'natural_image', 'natural-image-VSE', 'natural_image_VSE']
ICM = r"C:\Users\laura.gonzalez\OneDrive - ICM\Lab-Notebook\visualStim-protocols\NI_bank"

def stored_image(folder, image_id, offset, screen):
    """ uint8 image, oriented as the movie frames (as add_images_to_experiment) """
    img = load(os.path.join(folder, '%i.png' % (image_id+offset))).T
    NI = img_after_hist_normalization(np.rot90(adapt_to_screen_resolution(img, screen), k=3))
    source = np.rot90(NI, k=1)            # old natural_image.get_source_image
    movie = np.rot90(source, k=1)         # as in the movie (add_images_to_experiment)
    return np.array(np.round(255*np.clip(movie, 0, 1)), dtype='uint8')

def legacy_protocols(nwbfile):
    s = nwbfile.session_description
    meta = ast.literal_eval(s.replace('("', '').replace('",)', ''))
    if nwbfile.protocol is not None:
        meta |= ast.literal_eval(nwbfile.protocol)
    pids = []
    if meta.get('Stimulus') in LEGACY:
        pids.append(0)
    for k, v in meta.items():
        m = re.fullmatch(r'Protocol-(\d+)-Stimulus', k)
        if m and v in LEGACY:
            pids.append(int(m.group(1))-1)
    return meta, sorted(pids)

def legacy_protocol_ids(protocol):
    """ ids of the legacy natural-image protocols (protocol: content of protocol.json) """
    pids = [0] if protocol.get('Stimulus') in LEGACY else []
    for k, v in protocol.items():
        m = re.fullmatch(r'Protocol-(\d+)-Stimulus', k)
        if m and v in LEGACY:
            pids.append(int(m.group(1))-1)
    return sorted(pids)

def recording_folders(path):
    """ the recording folders in "path" (itself or below): with protocol.json and visual-stim.npy """
    for dirpath, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d.lower()!='movies' and not d.startswith('TSeries')]
        if ('protocol.json' in files) and ('visual-stim.npy' in files):
            yield dirpath

def add_to_recording_folder(folder, args, cache):
    """ images added to visual-stim.npy (original kept as visual-stim-original.npy) """
    with open(os.path.join(folder, 'protocol.json'), encoding='utf-8') as f:
        protocol = json.load(f)
    pids = legacy_protocol_ids(protocol)
    old_format = (protocol.get('Presentation')=='multiprotocol') and\
                    ('Protocol-1-Stimulus' not in protocol)
    if (not pids) and old_format:
        # old-format multiprotocol (subprotocol file paths only, old rig -> legacy
        #   "natural_image"): the natural-image subprotocols are found from their path
        pids = [int(k.split('-')[1])-1 for k, v in protocol.items()\
                    if re.fullmatch(r'Protocol-\d+', k) and ('atural' in str(v))]
    if not pids:
        return
    fn = os.path.join(folder, 'visual-stim.npy')
    VisualStim = np.load(fn, allow_pickle=True).item()
    if any(is_image_key(key) for key in VisualStim):
        print('[skip] images already stored:', folder); return
    ids = np.array(VisualStim['Image-ID'], dtype=object)
    protocol_id = np.array(VisualStim['protocol_id']) if 'protocol_id' in VisualStim\
                        else np.zeros(len(ids), int)
    screen = SCREENS[protocol['Screen']]
    new = {}
    for pid in pids:
        for image_id in sorted(set(int(i) for i in ids[protocol_id==pid] if i is not None)):
            key = (protocol['Screen'], image_id)
            if key not in cache:
                cache[key] = stored_image(args.folder, image_id, args.offset, screen)
            new[image_key(pid, image_id)] = cache[key]
    print('%s %s: %s' % ('[write]' if args.write else '[dry]', folder, list(new)))
    if args.write and new:
        backup = os.path.join(folder, 'visual-stim-original.npy')
        if not os.path.isfile(backup):
            shutil.copy2(fn, backup)
        VisualStim.update(new)
        np.save(fn, VisualStim)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--folder', default=ICM)
    p.add_argument('--offset', type=int, default=1)
    p.add_argument('--write', action='store_true')
    args = p.parse_args()
    cache = {}
    failed = []
    for fn in args.files:
      if os.path.isdir(fn):
        for folder in recording_folders(fn):
            try:
                add_to_recording_folder(folder, args, cache)
            except Exception as e:
                failed.append(folder); print('[FAILED]', folder, repr(e)[:120])
        continue
      try:
        with pynwb.NWBHDF5IO(fn, 'a' if args.write else 'r') as io:
            nwbfile = io.read()
            if VISUAL_STIM_IMAGES in nwbfile.stimulus_template:
                print('[skip] images already stored:', fn); continue
            meta, pids = legacy_protocols(nwbfile)
            if not pids:
                print('[skip] no legacy natural-image protocol:', fn); continue
            screen = SCREENS[meta['Screen']]
            ids = np.array(nwbfile.stimulus['Image-ID'].data[:, 0])
            protocol_id = np.array(nwbfile.stimulus['protocol_id'].data[:, 0]) \
                            if 'protocol_id' in nwbfile.stimulus else np.zeros(len(ids), int)
            images = []
            for pid in pids:
                for image_id in sorted(set(int(i) for i in ids[protocol_id==pid])):
                    key = (meta['Screen'], image_id)
                    if key not in cache:
                        cache[key] = stored_image(args.folder, image_id, args.offset, screen)
                    images.append(pynwb.image.GrayscaleImage(name=image_key(pid, image_id),
                        data=cache[key],
                        description='greyscale image of the protocol (0-255),'+\
                            ' oriented as the movie frames, before contrast, background and mask.'+\
                            ' Added afterwards from "%i.png" of %s (old pipeline)' %\
                                (image_id+args.offset, os.path.basename(args.folder))))
            print('%s %s: %s' % ('[write]' if args.write else '[dry]', os.path.basename(fn),
                                 [im.name for im in images]))
            if args.write and images:
                nwbfile.add_stimulus_template(pynwb.base.Images(name=VISUAL_STIM_IMAGES,
                        images=images,
                        description='images of the visual stimulation protocols,'+\
                            ' named "protocol_id-%i-Image-ID-%i"'))
                io.write(nwbfile)
      except Exception as e:
        failed.append(fn); print('[FAILED]', fn, repr(e)[:120])
    print('\n%i failed:' % len(failed))
    print(chr(10).join(failed))
