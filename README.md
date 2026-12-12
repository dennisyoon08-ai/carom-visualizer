# CAROM Air visualizer (Python)

A bird's-eye viewer and analysis tool for the **CAROM Air** drone trajectory dataset
(Duo Lu et al., "CARs On the Map tracked from the Air"). It reads the files exactly as described
in *CAROM Air Dataset Documentation (beta)*: `scene_track_data.csv/.npy`,
`scene_track_index.csv/.npy`, and the per-scene map folders.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Try it without the real data

`make_demo_data.py` writes a **synthetic** scene `S0` (signalized 4-way intersection, a simple
car-following model) in the documented CAROM file format. Every figure made from it is
labelled `[SYNTHETIC demo data]`.

```powershell
.\.venv\Scripts\python.exe make_demo_data.py
.\.venv\Scripts\python.exe visualize.py demo_data\tracks\S0_0_data.csv
```

## Use it with the real dataset

Download from the Google Drive folders linked in the documentation:
- **maps** (Section 3): one folder per scene, e.g. `maps/1000/map_local.png`, `map_local_to_xyz.csv`, ...
- **vehicle trajectory data** (Section 4): `1000_8_data.npy`, `1000_8_index.npy`, ...

Then:

```powershell
.\.venv\Scripts\python.exe visualize.py path\to\1000_8_data.npy --map path\to\maps\1000
```

If `--map` is left out, the viewer looks for a folder named after the scene (`1000`) next to the
data file, in `maps/`, or one or two levels up. The index file is found next to the data file.
`.npy` loads much faster than `.csv`.

### First thing to do with real data: check the map alignment

```powershell
.\.venv\Scripts\python.exe visualize.py path\to\1000_8_data.npy --check-map
```

This draws the ground X (red) and Y (green) axes on the map, like Figure 2.2 of the
documentation. Vehicles should sit in their lanes. The documentation leaves two conventions open,
and the loader makes these choices:

1. If `R_xyz2lmap.csv`/`t_xyz2lmap.csv` reproduce the two points in `map_local_to_xyz.csv`, they are
   used as is. Otherwise the scale comes from the two points and the handedness from `R`.
2. With only `map_local_to_xyz.csv`, `(m, n)` is taken as `(column, row)`. If the axes come out
   mirrored, add `--swap-mn`.

The console prints which method was used.

## Viewer controls

| Key | Action |
|---|---|
| space | play / pause (real time, with frames skipped if rendering falls behind) |
| ← / → | previous / next frame; with shift: 1 second |
| ↑ / ↓ | playback speed ×2 / ÷2 (0.125× to 16×) |
| home / end | first / last frame |
| click a vehicle | inspector panel: type, size, position, speed, heading, detector and estimator flags, lat/lon, plus its speed over time |
| c | color by vehicle group or by speed |
| t / v / l | toggle trails / velocity arrows (where the vehicle will be in 1 s) / ID labels |
| f | follow the selected vehicle (zoom in with the toolbar first) |
| esc | deselect |
| s | save a PNG of the current view |

Vehicles drawn with a dashed outline and faded fill are **predicted** on that frame
(`prediction > 0`): the tracker did not see them. The white edge marks the front of a vehicle.

## Batch outputs

```powershell
# analysis figures + one row per vehicle (CSV)
.\.venv\Scripts\python.exe visualize.py path\to\A2_0_data.npy --summary out

# a single frame, or a clip (.gif works out of the box; .mp4 needs ffmpeg on PATH)
.\.venv\Scripts\python.exe visualize.py path\to\A2_0_data.npy --snapshot frame.png --start 1200 --select 57
.\.venv\Scripts\python.exe visualize.py path\to\A2_0_data.npy --export clip.mp4 --start 0 --end 900
```

`--summary` writes `<track>_overview.png` (all trajectories, speed distribution, vehicles in view,
type counts, tracking duration), `<track>_speed_map.png` (mean speed per 2 m cell) and
`<track>_vehicles.csv` (per vehicle: type, first/last frame, duration, path length, mean/max speed,
size, fraction predicted, start/end position).

## Code layout

```
carom/
  schema.py     column indices and enum tables (Tables 3.1 / 3.2): the only file to edit if the format changes
  io.py         Track (data + index, frame lookup, per-vehicle rows) and SceneMap (image, XYZ<->pixel, lat/lon)
  geometry.py   vehicle footprints from position / heading / left / dimension
  player.py     interactive matplotlib viewer (blitted, ~25-30 fps) and video export
  analysis.py   per-vehicle table and summary figures
  synthetic.py  synthetic demo scene in CAROM format
visualize.py    command-line entry point
make_demo_data.py
```

`carom.io` and `carom.geometry` do not depend on the viewer, so later stages (a web viewer, a
keyboard-driven vehicle, a learned driving policy, a simulator) can reuse the same loader and
coordinate frames.

## Known limits

- Heading/left vectors are normalized before use: the documentation gives them "in meters" without
  saying how long they are.
- lat/lon in the inspector uses a local flat-earth approximation from `ref_point_llh.csv` and
  `R/t_xyz2esd.csv`. Good to about a centimeter within a few hundred meters of the origin.
- Data rows are trusted as delivered. The documentation notes occasional mis-tracks, mostly
  for trucks, trailers and motorcycles.

Dataset license: CC BY-NC-SA (see the dataset documentation).
