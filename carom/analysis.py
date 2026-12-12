"""Static summaries of a track: per-vehicle table + overview figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

from .io import SceneMap, Track
from .player import GROUP_COLOR, SPEED_CMAP, Projector, INK, INK2
from .schema import D, FPS, VEHICLE_TYPE, VEHICLE_GROUP, GROUP_ORDER


def vehicle_table(track: Track):
    """One row per vehicle_ID: lifetime, distance, speed stats, data quality."""
    import pandas as pd
    out = []
    for vid in track.vehicle_ids():
        idx = track.vehicle_rows(vid)
        p = track.pos[idx, :2]
        sp = track.speed[idx]
        fr = track.frame[idx]
        vt = int(np.bincount(track.vtype[idx]).argmax())
        dims = np.median(track.data[idx][:, D.DIM], axis=0)
        out.append(dict(
            vehicle_id=vid, vehicle_type=vt, type_name=VEHICLE_TYPE.get(vt, str(vt)),
            first_frame=int(fr[0]), last_frame=int(fr[-1]),
            duration_s=round((fr[-1] - fr[0] + 1) / FPS, 2),
            path_length_m=round(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), 2),
            mean_speed_mps=round(float(sp.mean()), 3), max_speed_mps=round(float(sp.max()), 3),
            length_m=round(float(dims[0]), 2), width_m=round(float(dims[1]), 2),
            predicted_frac=round(float((track.data[idx, D.PREDICTION] > 0).mean()), 3),
            start_x=round(float(p[0, 0]), 2), start_y=round(float(p[0, 1]), 2),
            end_x=round(float(p[-1, 0]), 2), end_y=round(float(p[-1, 1]), 2),
        ))
    return pd.DataFrame(out)


def _style(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color="#e7e7e7", lw=0.6)
    ax.set_axisbelow(True)


def _map_axes(ax, scene_map, track):
    proj = Projector(scene_map)
    if scene_map is not None:
        ax.imshow(scene_map.image, zorder=0)
        ax.set_xticks([]), ax.set_yticks([])
    else:
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)", color=INK2), ax.set_ylabel("y (m)", color=INK2)
        _style(ax)
    return proj


def summary_figures(track: Track, scene_map: SceneMap | None, out_dir: Path, min_frames: int = 15):
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9})
    out_dir.mkdir(parents=True, exist_ok=True)
    tab = vehicle_table(track)
    tab.to_csv(out_dir / f"{track.name}_vehicles.csv", index=False)
    keep = tab[tab.last_frame - tab.first_frame + 1 >= min_frames]
    written = [out_dir / f"{track.name}_vehicles.csv"]

    # 1) overview: trajectories, speed distribution, vehicles in view, type counts
    fig = plt.figure(figsize=(15, 9), facecolor="white")
    tag = "  [SYNTHETIC demo data]" if track.synthetic else ""
    fig.suptitle(f"CAROM Air track {track.name}: {len(tab)} vehicles over {track.duration_s / 60:.1f} min{tag}",
                 x=0.01, ha="left", fontsize=13, color=INK)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1], left=0.02, right=0.98, top=0.92, bottom=0.07,
                          wspace=0.28, hspace=0.38)

    ax = fig.add_subplot(gs[:, 0])
    proj = _map_axes(ax, scene_map, track)
    by_group = {}
    for vid in keep.vehicle_id:
        idx = track.vehicle_rows(int(vid))
        g = VEHICLE_GROUP.get(int(np.bincount(track.vtype[idx]).argmax()), "Car")
        by_group.setdefault(g, []).append(proj(track.pos[idx, :2]))
    for g in GROUP_ORDER:
        for seg in by_group.get(g, []):
            ax.plot(seg[:, 0], seg[:, 1], color=to_rgba(GROUP_COLOR[g], 0.45), lw=0.9)
    ax.legend(handles=[Patch(color=GROUP_COLOR[g], label=f"{g} ({len(by_group[g])})")
                       for g in GROUP_ORDER if g in by_group],
              loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#e7e7e7")
    ax.set_title("All trajectories", loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 1])
    _style(ax)
    ax.hist(keep.mean_speed_mps * 3.6, bins=30, color="#257de0", edgecolor="white", linewidth=1)
    ax.set_title("Mean speed per vehicle", loc="left", color=INK, fontsize=11)
    ax.set_xlabel("km/h", color=INK2), ax.set_ylabel("vehicles", color=INK2)

    ax = fig.add_subplot(gs[0, 2])
    _style(ax)
    n = track.vehicles_per_frame()
    t = np.arange(len(n)) / FPS / 60
    ax.plot(t, n, color="#257de0", lw=1.2)
    ax.set_ylim(0, n.max() * 1.15 + 1)
    ax.set_title("Vehicles in view", loc="left", color=INK, fontsize=11)
    ax.set_xlabel("track time (min)", color=INK2), ax.set_ylabel("vehicles", color=INK2)

    ax = fig.add_subplot(gs[1, 1])
    _style(ax)
    counts = tab.type_name.value_counts().sort_values()
    ax.barh(counts.index, counts.values, color="#257de0", height=0.6)
    for i, v in enumerate(counts.values):
        ax.text(v, i, f" {v}", va="center", color=INK, fontsize=8)
    ax.set_title("Vehicles by type", loc="left", color=INK, fontsize=11)
    ax.set_xlabel("vehicles", color=INK2)
    ax.grid(axis="y", visible=False)

    ax = fig.add_subplot(gs[1, 2])
    _style(ax)
    ax.hist(keep.duration_s, bins=30, color="#257de0", edgecolor="white", linewidth=1)
    ax.set_title("Time each vehicle is tracked", loc="left", color=INK, fontsize=11)
    ax.set_xlabel("seconds", color=INK2), ax.set_ylabel("vehicles", color=INK2)

    pred = (track.data[:, D.PREDICTION] > 0).mean() * 100
    fig.text(0.01, 0.015, f"{pred:.1f}% of state rows are predictions (vehicle not observed on that frame). "
             f"Vehicles tracked for fewer than {min_frames} frames are left out of the trajectory, speed and duration plots.",
             color=INK2, fontsize=8.5)
    p = out_dir / f"{track.name}_overview.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    written.append(p)

    # 2) mean speed per 2 m cell on the map
    fig, ax = plt.subplots(figsize=(10, 9), facecolor="white")
    proj = _map_axes(ax, scene_map, track)
    cell = 2.0
    xy = track.pos[:, :2]
    ij = np.floor(xy / cell).astype(int)
    key, inv = np.unique(ij, axis=0, return_inverse=True)
    inv = inv.ravel()
    sums = np.bincount(inv, weights=track.speed)
    cnts = np.bincount(inv)
    ok = cnts >= 10
    mean = sums[ok] / cnts[ok]
    vmax = float(np.percentile(mean, 98)) if len(mean) else 1
    from matplotlib.collections import PolyCollection
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * cell
    polys = [proj(k * cell + sq) for k in key[ok]]
    pc = PolyCollection(polys, facecolors=SPEED_CMAP(np.clip(mean / vmax, 0, 1)), edgecolors="none", alpha=0.85)
    ax.add_collection(pc)
    if scene_map is None:
        ax.autoscale_view()
    sm = plt.cm.ScalarMappable(cmap=SPEED_CMAP, norm=plt.Normalize(0, vmax * 3.6))
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("mean speed (km/h)", color=INK)
    cb.outline.set_edgecolor("#c2c2c2")
    ax.set_title(f"Mean speed per {cell:g} m cell, track {track.name} (cells with at least 10 samples)"
                 + ("  [SYNTHETIC demo data]" if track.synthetic else ""),
                 loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    p = out_dir / f"{track.name}_speed_map.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    written.append(p)
    return written
