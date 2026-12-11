# Field of View on the window image and on the visual areas

In the **Field of View** section of each recording page,
[Build-Notebook-Dataviz-for-All.py](Build-Notebook-Dataviz-for-All.py) builds one figure (`figs/<recording>-FOV.svg`):

| | column 1 | column 2 | column 3 |
|---|---|---|---|
| **top row** | window image + zero (yellow cross) + 2P FOV (square) | window image + visual areas + 2P FOV | – |
| **bottom row** | 2P mean image | 2P max projection | 2P mean image + ROIs |

The 2P images in the bottom row are rotated by 180°, so that they have the same orientation as the window image.

**Everything is read from the NWB file.** The plots are in physion: `physion/dataviz/window.py`.

---

## Where the information comes from

| What | In the NWB | Who provides it |
|---|---|---|
| FOV position (µm, relative to the zero) | `imaging_plane.location` = `coords from 0-ref: (x=..., y=...)` (Bruker stage position) | automatic |
| FOV depth and size | `imaging_plane.description`, 2P image size × `grid_spacing` | automatic |
| Window images, retinotopic maps | `window` module, from the intrinsic session folder | automatic |
| Scale of the window image (µm/pixel) | `window` module, from `Height-of-Microscope-Camera-Image-in-mm` in the intrinsic `metadata.json` (default 2.7 mm) | automatic |
| Visual areas | `window` module, from `segmentation.npy` | **you: segmentation (step 1)** |
| Zero position in the window image | `window` module, from `reference-points.json` | **you: click it (step 2)** |

In the NWB, the window images are stored at half the camera resolution (`image_subsampling` = 2),
and all the pixel positions of the `window` module are in those stored images.

---

## What to do for each new mouse

### 1. Segment the visual areas (once per intrinsic session)

In `physion/notebooks/Retinotopic-Maps.py`:

1. Set `dataFolder` to the intrinsic session (`<dataset>/Processed/intrinsic_img/<day>/<time>`).
2. Adjust `segmentation_params` until the areas look right.
3. Optional: give names to the areas in `AREA_NAMES` (e.g. `{'patch02': 'V1'}`).
4. Run the **Save the segmentation** cell → `segmentation.npy` (and `segmentation.png` from the summary plot) in the session folder.

The intrinsic analysis GUI also saves `segmentation.npy` (its **save** button, after the segmentation).

### 2. Click the zero (once per mouse, and each time the zero is set again)

`python -m physion` → **Assembling → FOV coordinates**:

1. **load intrinsic session**: the same session folder.
2. **load 2P zero image** (optional): a recording folder of that day. The 2P image of the zero
   (the subfolder containing `zero`, e.g. `SingleImage-...-zero227`) is shown on the right, to match the vessels.
   The day of this recording becomes the date of the new points.
3. **Left click** on the zero in the window image (right click: remove the nearest point).
   The points are named `1`, `2`, ...; names and dates can be changed in the table.
4. **save** → `reference-points.json` in the session folder.

If the zero was set again later, add a new point with the date of that day:
each recording uses the **latest point dated on or before its day** (otherwise the first point).

### 3. DataTable (optional columns)

| Sheet | Column | Example | When needed |
|---|---|---|---|
| `Subjects` | `intrinsic_session` | `2026_11_02/17-28-23` | when the mouse has several intrinsic sessions (otherwise found from the subject in `metadata.json`) |
| `Subjects` | `window-image` | `vasculature` | to use another image than the one of `reference-points.json` |
| `Recordings` | `reference_point` | `2` | to force another point than the one chosen by date |

The old `zero_px_x` / `zero_px_y` columns still work when there is no `reference-points.json`.
To convert them once: `python -m physion.assembling.add_window path\DataTable.xlsx --export-points`.

### 4. Build the NWB files

- **New NWB files** built from the DataTable get the `window` module automatically.
- **Existing NWB files**, or after a new segmentation / new point:

  ```
  python -m physion.assembling.add_window path\DataTable.xlsx            # adds it where missing
  python -m physion.assembling.add_window path\DataTable.xlsx --force    # replaces it
  ```
  (each `--force` adds ~3 MB to the file: HDF5 does not free the replaced data, a rebuild does)

### 5. Build the notebook

Run [Build-Notebook-Dataviz-for-All.py](Build-Notebook-Dataviz-for-All.py) (set `folder` to the dataset folder).

---

## In your own analysis

```python
from physion.analysis.read_NWB import Data
from physion.dataviz.window import show_window_with_FOV, show_window_with_areas

data = Data('...nwb')
window = data.load_window()   # dict: 'images', 'zero_px', 'um_per_px', 'maps', 'areas', 'areas_table', ...
show_window_with_areas(data, with_names=True)
```

---

## Calibration of the rig (once)

The square is placed correctly only if all of these are right:

| What | Setting | Status |
|---|---|---|
| Square size | from the NWB | reliable |
| Scale of the window image | `Height-of-Microscope-Camera-Image-in-mm` in the intrinsic `metadata.json` (default 2.7 mm) | **to check** |
| Zero position | your click (step 2) | depends on the click |
| Directions of the stage axes in the image | `STAGE_X_SIGN`, `STAGE_Y_SIGN` (+1 or −1) | **to check** |
| Rotation of the stage axes in the image | `STAGE_ANGLE_DEG` | **to check** (0 for now) |

These constants are at the top of `physion/dataviz/window.py`. They are applied when plotting, so changing them needs no NWB rebuild.

### How to check

- **Blood vessels**: the large surface vessels must be at the same place in the 2P image and in the window image under the square.
  - The vessels are too big or too small: the scale (2.7 mm) is wrong.
  - The vessels are shifted: the zero point is wrong.
  - The vessels are mirrored or rotated: `STAGE_X_SIGN` / `STAGE_Y_SIGN` / `STAGE_ANGLE_DEG` are wrong.
  - Check first with the 2P image of the zero (at the surface, so the vessels are clear), then with a shallow recording far from the zero.
- **Directions of the axes**: move the stage by +500 µm in X, then in Y, and take one image each time.
  The image must move in the same direction as the square in the figure.
  The 2P images are displayed rotated by 180°: if the square is mirrored around the cross, try `STAGE_X_SIGN = STAGE_Y_SIGN = -1`.
- **Scale of the window image**: take one picture of a micrometer slide or a ruler with the intrinsic camera,
  and compare the real height of the image with the 2.7 mm of `metadata.json`.
- **Consistency**: recordings of the same mouse at different positions must put their squares on the vessels seen in their 2P images.

---

## Messages and what they mean

| Message | What to do |
|---|---|
| `no window imaging in the NWB file` | run `python -m physion.assembling.add_window path\DataTable.xlsx` |
| `no reference point (FOV coordinates GUI)` | click the zero (step 2), then `add_window ... --force` |
| `no segmentation (Retinotopic-Maps notebook)` | segment (step 1), then `add_window ... --force` |
| `no FOV coordinates in NWB` | old NWB without the stage position: rebuild the NWB with the current physion |
| `several intrinsic sessions ...` (when building) | set `intrinsic_session` in the `Subjects` sheet |
| `maps (...) and window image (...) have different aspect ratios` | the window image is not from the same camera as the maps: use a `vasculature*.tif` of the segmented session |
