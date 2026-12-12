"""Synthetic CAROM-format demo data: a signalized 4-way intersection.

Writes files laid out exactly as the documentation describes, so the visualizer
can be exercised before the real dataset is downloaded:

    <out>/maps/S0/map_local.png, map_local_mask.png, map_local_to_xyz.csv,
                  map_local_to_wgs.csv, ref_point_llh.csv,
                  R_xyz2lmap.csv, t_xyz2lmap.csv, R_xyz2esd.csv, t_xyz2esd.csv
    <out>/tracks/S0_0_data.csv/.npy, S0_0_index.csv/.npy

The traffic is a simple model (Intelligent Driver Model + fixed signal cycle).
It is NOT real data; everything is labelled "S0 (synthetic)".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .schema import D, I, FPS

LANE = 3.5           # m
HALF_ROAD = 7.0      # two lanes each way
ARM = 60.0           # approach length, m
STOP = 9.0           # stop line distance from center, m
PX_PER_M = 10.0
MAP_PX = 1200
MAP_ROT_DEG = 18.0   # road orientation on the north-up image

# type: (probability, length, width, height, desired speed m/s)
TYPES = {3: (0.42, 4.6, 1.85, 1.45, 13.5), 1: (0.30, 4.9, 1.95, 1.75, 13.0),
         2: (0.12, 5.6, 2.0, 1.9, 12.5), 4: (0.07, 7.5, 2.4, 3.0, 11.0),
         8: (0.03, 12.0, 2.55, 3.2, 10.5), 7: (0.06, 2.1, 0.8, 1.4, 12.5)}


# ---------------------------------------------------------------------------
# geometry of the synthetic map
# ---------------------------------------------------------------------------
def _xy_to_px_matrix():
    th = np.radians(MAP_ROT_DEG)
    c, s = np.cos(th), np.sin(th)
    # x east-ish rotated by th on screen; image rows point down (reflection in 2D).
    A = PX_PER_M * np.array([[c, -s], [-s, -c]])
    t = np.array([MAP_PX / 2, MAP_PX / 2])
    return A, t


def _paint_map(rng) -> tuple[np.ndarray, np.ndarray]:
    A, t = _xy_to_px_matrix()
    Ainv = np.linalg.inv(A)
    rr, cc = np.mgrid[0:MAP_PX, 0:MAP_PX]
    px = np.stack([cc.ravel() + 0.5, rr.ravel() + 0.5], 1)
    xy = (px - t) @ Ainv.T
    x, y = xy[:, 0].reshape(MAP_PX, MAP_PX), xy[:, 1].reshape(MAP_PX, MAP_PX)

    # ground: dry desert tones with blotchy noise
    img = np.empty((MAP_PX, MAP_PX, 3))
    noise = rng.normal(0, 1, (MAP_PX // 8 + 1, MAP_PX // 8 + 1))
    noise = np.kron(noise, np.ones((8, 8)))[:MAP_PX, :MAP_PX]
    img[:] = np.array([0.74, 0.69, 0.58])
    img += 0.025 * noise[..., None]
    img += rng.normal(0, 0.012, img.shape)

    ew = np.abs(y) < HALF_ROAD
    ns = np.abs(x) < HALF_ROAD
    road = ew | ns
    sidewalk = (np.abs(y) < HALF_ROAD + 2.5) | (np.abs(x) < HALF_ROAD + 2.5)
    img[sidewalk & ~road] = [0.80, 0.79, 0.76]
    img[road] = [0.33, 0.33, 0.34]
    img[road] += rng.normal(0, 0.015, (road.sum(), 3))
    box = (np.abs(x) < HALF_ROAD) & (np.abs(y) < HALF_ROAD)

    # markings
    yellow = np.array([0.93, 0.78, 0.22])
    white = np.array([0.95, 0.95, 0.95])
    img[ew & ~box & (np.abs(y) < 0.12)] = yellow
    img[ns & ~box & (np.abs(x) < 0.12)] = yellow
    dash_x = (np.mod(x, 6.0) < 3.0)
    dash_y = (np.mod(y, 6.0) < 3.0)
    img[ew & ~box & (np.abs(np.abs(y) - LANE) < 0.08) & dash_x & (np.abs(x) > STOP)] = white
    img[ns & ~box & (np.abs(np.abs(x) - LANE) < 0.08) & dash_y & (np.abs(y) > STOP)] = white
    img[(np.abs(np.abs(x) - STOP) < 0.25) & ew & (np.sign(x) == np.sign(y))] = white
    img[(np.abs(np.abs(y) - STOP) < 0.25) & ns & (np.sign(x) == -np.sign(y))] = white
    # crosswalk stripes
    for d in (STOP + 1.2, -(STOP + 1.2)):
        img[ew & (np.abs(x - d) < 1.0) & (np.mod(y, 1.2) < 0.6)] = white * 0.95
        img[ns & (np.abs(y - d) < 1.0) & (np.mod(x, 1.2) < 0.6)] = white * 0.95

    img = np.clip(img, 0, 1)
    mask = (road & (np.abs(x) < ARM) & (np.abs(y) < ARM)).astype(float)
    return img, mask


# ---------------------------------------------------------------------------
# paths and traffic
# ---------------------------------------------------------------------------
def _canonical_path(turn: str, step=0.2) -> np.ndarray:
    """Eastbound approach (from -x), right-hand traffic. Returns (K, 2) points."""
    pts = [np.stack([np.arange(-ARM, -HALF_ROAD, step), np.full(int(np.ceil((ARM - HALF_ROAD) / step)), -LANE / 2)], 1)]
    if turn == "straight":
        xs = np.arange(-HALF_ROAD, ARM, step)
        pts.append(np.stack([xs, np.full_like(xs, -LANE / 2)], 1))
    else:
        if turn == "right":
            c, r, a0, a1 = np.array([-HALF_ROAD, -HALF_ROAD]), HALF_ROAD - LANE / 2, np.pi / 2, 0.0
            end, d = np.array([-LANE / 2, -HALF_ROAD]), np.array([0, -1.0])
        else:
            c, r, a0, a1 = np.array([-HALF_ROAD, HALF_ROAD]), HALF_ROAD + LANE / 2, -np.pi / 2, 0.0
            end, d = np.array([LANE / 2, HALF_ROAD]), np.array([0, 1.0])
        n = max(int(abs(a1 - a0) * r / step), 2)
        a = np.linspace(a0, a1, n)
        pts.append(c + r * np.stack([np.cos(a), np.sin(a)], 1))
        k = np.arange(step, ARM - HALF_ROAD, step)
        pts.append(end + k[:, None] * d)
    return np.concatenate(pts)


def _rot(k):
    a = k * np.pi / 2
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


class _Path:
    def __init__(self, pts):
        self.pts = pts
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self.s = np.concatenate([[0], np.cumsum(seg)])
        self.length = self.s[-1]

    def pose(self, s):
        s = np.clip(s, 0, self.length - 1e-6)
        i = np.searchsorted(self.s, s) - 1
        i = np.clip(i, 0, len(self.pts) - 2)
        f = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        p = self.pts[i] + f * (self.pts[i + 1] - self.pts[i])
        h = self.pts[i + 1] - self.pts[i]
        return p, h / np.linalg.norm(h)


def _simulate(rng, duration_s: float):
    paths = {(k, t): _Path(_canonical_path(t) @ _rot(k).T) for k in range(4) for t in ("straight", "left", "right")}
    s_stop = ARM - STOP
    n_frames = int(duration_s * FPS)
    dt = 1 / FPS
    cycle, green = 32.0, 14.0

    vehicles, next_id, rows = [], 1, []
    next_spawn = {k: rng.uniform(0, 4) for k in range(4)}
    type_ids = list(TYPES)
    probs = np.array([TYPES[t][0] for t in type_ids])
    for f in range(n_frames):
        tm = f * dt
        # spawn
        for k in range(4):
            if tm >= next_spawn[k]:
                last = [v for v in vehicles if v["k"] == k and v["s"] < 15]
                if not last:
                    vt = int(rng.choice(type_ids, p=probs / probs.sum()))
                    _, L, W, H, v0 = TYPES[vt]
                    turn = rng.choice(["straight", "left", "right"], p=[0.68, 0.14, 0.18])
                    vehicles.append(dict(id=next_id, k=k, turn=turn, path=paths[(k, turn)], s=0.0,
                                         v=v0 * rng.uniform(0.75, 0.95), v0=v0 * rng.uniform(0.85, 1.1),
                                         type=vt, L=L * rng.uniform(0.95, 1.05), W=W, H=H,
                                         occl=0, born=f))
                    next_id += 1
                    next_spawn[k] = tm + rng.exponential(4.5) + 1.2
        phase = tm % cycle
        green_axis = 0 if phase < green else (1 if cycle / 2 <= phase < cycle / 2 + green else None)

        # IDM step
        for v in vehicles:
            v0 = v["v0"] if v["turn"] == "straight" else min(v["v0"], 7.0)
            if v["turn"] != "straight" and v["s"] < s_stop - 30:
                v0 = v["v0"]
            gap, dv = 1e9, 0.0
            for u in vehicles:
                if u is v or u["k"] != v["k"] or u["s"] <= v["s"]:
                    continue
                g = u["s"] - v["s"] - (u["L"] + v["L"]) / 2
                if g < gap:
                    gap, dv = g, v["v"] - u["v"]
            front = v["s"] + v["L"] / 2
            red = green_axis != v["k"] % 2
            if red and front < s_stop + 0.5:
                g = s_stop - front
                stoppable = v["v"] ** 2 / (2 * 3.0) < g + 1.0
                if stoppable and g < gap:
                    gap, dv = max(g, 0.05), v["v"]
            a_max, b, T, s0 = 1.6, 2.2, 1.3, 2.0
            ss = s0 + v["v"] * T + v["v"] * dv / (2 * np.sqrt(a_max * b))
            acc = a_max * (1 - (v["v"] / v0) ** 4 - (max(ss, 0) / max(gap, 0.1)) ** 2)
            acc = max(acc, -7.0)
            v["acc"] = acc
            v["v"] = max(0.0, v["v"] + acc * dt)
            v["s"] += v["v"] * dt
        vehicles = [v for v in vehicles if v["s"] < v["path"].length - 0.5]

        # export rows (sorted by vehicle id, as a tracker would)
        for v in sorted(vehicles, key=lambda q: q["id"]):
            p, h = v["path"].pose(v["s"])
            if v["occl"] == 0 and rng.random() < 0.002:
                v["occl"] = int(rng.integers(4, 15))
            pred = 0
            if v["occl"] > 0:
                v["occl"] -= 1
                pred = int(rng.integers(1, 15))
            noise = 0.04 if pred == 0 else 0.12
            pos = np.array([*(p + rng.normal(0, noise, 2)), 0.0])
            hd = np.array([*h, 0.0])
            left = np.array([-h[1], h[0], 0.0])
            vel = np.array([*(h * v["v"] + rng.normal(0, 0.08, 2)), 0.0])
            row = np.zeros(D.NCOLS)
            row[D.FRAME], row[D.DETECTOR], row[D.ESTIMATOR] = f, 2 if pred == 0 else 0, 1
            row[D.VID], row[D.VTYPE], row[D.PREDICTION] = v["id"], v["type"], pred
            row[D.HEADING_FLAG] = 0 if pred else rng.choice([10, 10, 10, 8, 9])
            row[D.MOTION_FLAG] = 0 if pred else (8 if v["v"] > 1 else 7)
            row[D.SHAPE_UC] = 0 if pred else abs(rng.normal(0.6, 0.2))
            row[D.HEADING], row[D.LEFT] = hd, left
            row[D.DIM], row[D.DIM_UC] = [v["L"], v["W"], v["H"]], [0.08, 0.05, 0.2]
            row[D.POS] = pos
            pv = (noise * (1 + pred * 0.3)) ** 2
            row[D.POS_COV] = np.diag([pv, pv, 0.01]).ravel()
            row[D.VEL] = vel
            row[D.VEL_COV] = np.diag([0.04, 0.04, 0.0]).ravel()
            rows.append(row)
    return np.array(rows), n_frames


def _index(data: np.ndarray, n_frames: int) -> np.ndarray:
    fr = data[:, D.FRAME].astype(int)
    counts = np.bincount(fr, minlength=n_frames)
    offs = np.concatenate([[0], np.cumsum(counts)[:-1]])
    idx = np.zeros((n_frames, I.NCOLS))
    idx[:, I.FRAME] = np.arange(n_frames)
    idx[:, I.ROW_OFFSET] = offs
    idx[:, I.NR_VEHICLES] = counts
    skip = 450  # pretend the first 15 s of the original video were dropped
    idx[:, I.ORIG_FILE] = (np.arange(n_frames) + skip) // 9000
    idx[:, I.ORIG_IMAGE] = (np.arange(n_frames) + skip) % 9000
    K = np.array([[2900, 0, 1920], [0, 2900, 1080], [0, 0, 1.0]])
    idx[:, I.K] = K.ravel()
    idx[:, I.R] = np.diag([1.0, -1.0, -1.0]).ravel()
    idx[:, I.T] = [0, 0, 120.0]
    return idx


def _save(arr, base: Path, int_cols: int):
    np.save(base.with_suffix(".npy"), arr)
    fmt = ["%d"] * int_cols + ["%.6f"] * (arr.shape[1] - int_cols)
    np.savetxt(base.with_suffix(".csv"), arr, fmt=fmt, delimiter=",")


def generate(out: str | Path = "demo_data", duration_s: float = 120.0, seed: int = 7) -> tuple[Path, Path]:
    out = Path(out)
    rng = np.random.default_rng(seed)
    mdir, tdir = out / "maps" / "S0", out / "tracks"
    mdir.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt
    img, mask = _paint_map(rng)
    plt.imsave(mdir / "map_local.png", img)
    plt.imsave(mdir / "map_local_mask.png", mask, cmap="gray")

    A, t = _xy_to_px_matrix()
    o_px = t
    x_px = A @ np.array([10.0, 0.0]) + t
    np.savetxt(mdir / "map_local_to_xyz.csv",
               np.array([[*o_px, 0, 0, 0, 0], [*x_px, 0, 10, 0, 0]]), delimiter=",", fmt="%.4f")
    ref = np.array([np.radians(33.4200), np.radians(-111.9300), 360.0])  # placeholder, Tempe-ish
    np.savetxt(mdir / "map_local_to_wgs.csv", np.array([[*o_px, 0, *ref]]), delimiter=",", fmt="%.10f")
    np.savetxt(mdir / "ref_point_llh.csv", ref.reshape(3, 1), delimiter=",", fmt="%.10f")
    R3 = np.zeros((3, 3))
    R3[:2, :2], R3[2, 2] = A, -PX_PER_M
    np.savetxt(mdir / "R_xyz2lmap.csv", R3, delimiter=",", fmt="%.8f")
    np.savetxt(mdir / "t_xyz2lmap.csv", np.array([*t, 0]).reshape(3, 1), delimiter=",", fmt="%.4f")
    th = np.radians(MAP_ROT_DEG)
    # xyz -> east/south/down: x points th CCW from east
    Res = np.array([[np.cos(th), -np.sin(th), 0], [-np.sin(th), -np.cos(th), 0], [0, 0, -1.0]])
    np.savetxt(mdir / "R_xyz2esd.csv", Res, delimiter=",", fmt="%.8f")
    np.savetxt(mdir / "t_xyz2esd.csv", np.zeros((3, 1)), delimiter=",", fmt="%.4f")

    data, n_frames = _simulate(rng, duration_s)
    idx = _index(data, n_frames)
    _save(data, tdir / "S0_0_data", D.INT_COLS)
    _save(idx, tdir / "S0_0_index", 5)
    (tdir / "S0_0_SYNTHETIC.txt").write_text(
        "S0_0 is synthetic demo data generated by carom/synthetic.py (IDM traffic model), not CAROM Air data.\n")
    return tdir / "S0_0_data.csv", mdir
