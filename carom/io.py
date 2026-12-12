"""Loading CAROM Air track data (data + index files) and scene maps."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .schema import D, I, FPS


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def read_numeric_csv(path: Path) -> np.ndarray:
    """Read a numeric CSV, with or without a header row, into a 2D float array."""
    path = Path(path)
    with open(path, "r", encoding="utf-8-sig") as f:
        first = f.readline()
    fields = [x.strip() for x in re.split(r"[,\s]+", first.strip()) if x.strip()]
    skip = 0 if fields and all(_is_number(x) for x in fields) else 1
    try:
        import pandas as pd  # much faster than numpy for big files
        arr = pd.read_csv(path, header=None, skiprows=skip,
                          sep="," if "," in first else r"\s+").to_numpy(dtype=float)
    except ImportError:
        arr = np.loadtxt(path, delimiter="," if "," in first else None, skiprows=skip, ndmin=2)
    return np.atleast_2d(arr)


def _load_array(base: Path) -> np.ndarray:
    """Load base.npy if present (faster), else base.csv."""
    npy, csv = base.with_suffix(".npy"), base.with_suffix(".csv")
    if npy.exists():
        return np.atleast_2d(np.load(npy, allow_pickle=False)).astype(float)
    if csv.exists():
        return read_numeric_csv(csv)
    raise FileNotFoundError(f"Neither {npy.name} nor {csv.name} found in {base.parent}")


# ---------------------------------------------------------------------------
# Track
# ---------------------------------------------------------------------------
class Track:
    """One video track: per-frame vehicle states.

    data   : (N, 45) array, Table 3.1
    index  : (F, >=3) array, Table 3.2
    """

    def __init__(self, data: np.ndarray, index: np.ndarray | None, name: str = "track"):
        if data.shape[1] < D.NCOLS:
            raise ValueError(f"data has {data.shape[1]} columns, expected {D.NCOLS}")
        self.name = name
        self.synthetic = False
        self.scene, _, self.track_id = name.rpartition("_") if "_" in name else (name, "", "")
        self.data = data
        self.frame = data[:, D.FRAME].astype(np.int64)
        self.vid = data[:, D.VID].astype(np.int64)
        self.vtype = data[:, D.VTYPE].astype(np.int64)
        self.pos = data[:, D.POS]
        self.vel = data[:, D.VEL]
        self.speed = np.hypot(self.vel[:, 0], self.vel[:, 1])

        self.index = index
        self._build_frame_lookup()
        self._vehicle_rows: dict[int, np.ndarray] | None = None

    # -- construction -----------------------------------------------------
    @classmethod
    def load(cls, data_path: str | Path, index_path: str | Path | None = None) -> "Track":
        data_path = Path(data_path)
        stem = data_path.with_suffix("")
        name = re.sub(r"_data$", "", stem.name)
        data = _load_array(stem)
        synthetic = stem.with_name(f"{name}_SYNTHETIC.txt").exists()

        index = None
        if index_path is not None:
            index = _load_array(Path(index_path).with_suffix(""))
        else:
            guess = stem.with_name(re.sub(r"_data$", "_index", stem.name))
            if guess != stem and (guess.with_suffix(".npy").exists() or guess.with_suffix(".csv").exists()):
                index = _load_array(guess)
        tr = cls(data, index, name)
        tr.synthetic = synthetic
        return tr

    def _build_frame_lookup(self):
        """Map export_image_ID -> (row_offset, n_rows).

        Uses the index file if it is consistent with the data; otherwise rebuilds
        the lookup from the data itself (rows are grouped by frame).
        """
        lo = int(self.frame.min()) if len(self.frame) else 0
        hi = int(self.frame.max()) if len(self.frame) else 0
        if self.index is not None and self.index.shape[1] >= I.MIN_COLS:
            lo = min(lo, int(self.index[:, I.FRAME].min()))
            hi = max(hi, int(self.index[:, I.FRAME].max()))
        self.first_frame, self.last_frame = lo, hi
        n = hi - lo + 1
        self._off = np.zeros(n, np.int64)
        self._cnt = np.zeros(n, np.int64)

        ok = False
        if self.index is not None and self.index.shape[1] >= I.MIN_COLS:
            f = self.index[:, I.FRAME].astype(np.int64) - lo
            off = self.index[:, I.ROW_OFFSET].astype(np.int64)
            cnt = self.index[:, I.NR_VEHICLES].astype(np.int64)
            valid = (cnt == 0) | ((off >= 0) & (off + cnt <= len(self.frame)))
            if valid.all():
                # spot-check that the rows really belong to the frames
                has = cnt > 0
                ok = bool(np.all(self.frame[off[has]] - lo == f[has])) if has.any() else True
            if ok:
                self._off[f], self._cnt[f] = off, cnt
            else:
                print("[carom] index file disagrees with data file; rebuilding frame lookup from data")
        if not ok:
            order = np.argsort(self.frame, kind="stable")
            if not np.all(order == np.arange(len(order))):
                self.data, self.frame, self.vid, self.vtype = (self.data[order], self.frame[order],
                                                               self.vid[order], self.vtype[order])
                self.pos, self.vel, self.speed = self.data[:, D.POS], self.data[:, D.VEL], self.speed[order]
            uniq, start, cnt = np.unique(self.frame, return_index=True, return_counts=True)
            self._off[uniq - lo], self._cnt[uniq - lo] = start, cnt

    # -- queries ----------------------------------------------------------
    @property
    def n_frames(self) -> int:
        return self.last_frame - self.first_frame + 1

    @property
    def duration_s(self) -> float:
        return self.n_frames / FPS

    def frame_slice(self, f: int) -> slice:
        i = f - self.first_frame
        if i < 0 or i >= len(self._off):
            return slice(0, 0)
        return slice(int(self._off[i]), int(self._off[i] + self._cnt[i]))

    def vehicles_per_frame(self) -> np.ndarray:
        return self._cnt.copy()

    def vehicle_rows(self, vid: int) -> np.ndarray:
        """Row indices of one vehicle, sorted by frame."""
        if self._vehicle_rows is None:
            order = np.lexsort((self.frame, self.vid))
            v = self.vid[order]
            cuts = np.flatnonzero(np.diff(v)) + 1
            groups = np.split(order, cuts)
            self._vehicle_rows = {int(self.vid[g[0]]): g for g in groups if len(g)}
        return self._vehicle_rows.get(int(vid), np.empty(0, np.int64))

    def vehicle_ids(self) -> list[int]:
        self.vehicle_rows(-1)  # build cache
        return sorted(self._vehicle_rows)

    def camera(self, f: int):
        """(K, R, t) for frame f if the index file carries camera parameters, else None."""
        if self.index is None or self.index.shape[1] < I.NCOLS:
            return None
        rows = np.flatnonzero(self.index[:, I.FRAME].astype(np.int64) == f)
        if not len(rows):
            return None
        r = self.index[rows[0]]
        return r[I.K].reshape(3, 3), r[I.R].reshape(3, 3), r[I.T].copy()

    def original_frame(self, f: int):
        """(original_file_ID, original_image_ID) for frame f, if known."""
        if self.index is None or self.index.shape[1] <= I.ORIG_IMAGE:
            return None
        i = f - int(self.index[0, I.FRAME])
        if 0 <= i < len(self.index) and int(self.index[i, I.FRAME]) == f:
            return int(self.index[i, I.ORIG_FILE]), int(self.index[i, I.ORIG_IMAGE])
        return None


# ---------------------------------------------------------------------------
# Scene map
# ---------------------------------------------------------------------------
@dataclass
class Similarity2D:
    """pixel = s * A @ xy + t, with A a 2x2 rotation (det +1) or reflection (det -1)."""
    s: float
    A: np.ndarray
    t: np.ndarray

    def apply(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, float)
        return (self.s * (xy @ self.A.T)) + self.t

    def inverse(self, px: np.ndarray) -> np.ndarray:
        px = np.asarray(px, float)
        return ((px - self.t) @ self.A) / self.s

    @property
    def px_per_m(self) -> float:
        return self.s


def _fit_similarity(xy: np.ndarray, px: np.ndarray, det_sign: int) -> Similarity2D:
    """Exact similarity from two point correspondences with a chosen handedness."""
    dxy, dpx = xy[1] - xy[0], px[1] - px[0]
    s = np.linalg.norm(dpx) / np.linalg.norm(dxy)
    a_xy, a_px = np.arctan2(dxy[1], dxy[0]), np.arctan2(dpx[1], dpx[0])
    if det_sign > 0:
        th = a_px - a_xy
        A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    else:  # reflection: A = Rot(th) @ diag(1, -1)
        th = a_px + a_xy
        A = np.array([[np.cos(th), np.sin(th)], [np.sin(th), -np.cos(th)]])
    t = px[0] - s * A @ xy[0]
    return Similarity2D(s, A, t)


class SceneMap:
    """A scene folder: map_local.png plus calibration CSVs (doc Section 3).

    Image pixel convention used here: (col, row) = (m, n), origin at the top-left.
    """

    def __init__(self, folder: str | Path, swap_mn: bool = False, verbose: bool = True):
        self.folder = Path(folder)
        self.name = self.folder.name
        import matplotlib.image as mpimg

        img_path = self.folder / "map_local.png"
        if not img_path.exists():
            raise FileNotFoundError(f"{img_path} not found")
        self.image = mpimg.imread(img_path)
        mask_path = self.folder / "map_local_mask.png"
        self.mask = mpimg.imread(mask_path) if mask_path.exists() else None

        self.xy2px, self.method = self._calibrate(swap_mn)
        if verbose:
            print(f"[carom] map {self.name}: {self.image.shape[1]}x{self.image.shape[0]} px, "
                  f"{self.xy2px.px_per_m:.2f} px/m, transform from {self.method}")

        # geodetic reference (optional)
        self.ref_llh = None
        p = self.folder / "ref_point_llh.csv"
        if p.exists():
            self.ref_llh = read_numeric_csv(p).ravel()[:3]
        elif (self.folder / "map_local_to_wgs.csv").exists():
            self.ref_llh = read_numeric_csv(self.folder / "map_local_to_wgs.csv").ravel()[3:6]
        self.R_xyz2esd = self._opt_matrix("R_xyz2esd.csv", (3, 3))
        self.t_xyz2esd = self._opt_matrix("t_xyz2esd.csv", (3,))

    def _opt_matrix(self, name, shape):
        p = self.folder / name
        return read_numeric_csv(p).reshape(shape) if p.exists() else None

    def _calibrate(self, swap_mn: bool):
        corr = None
        p = self.folder / "map_local_to_xyz.csv"
        if p.exists():
            c = read_numeric_csv(p)
            if c.shape[0] >= 2 and c.shape[1] >= 6:
                mn, xy = c[:2, 0:2].copy(), c[:2, 3:5].copy()
                if swap_mn:
                    mn = mn[:, ::-1]
                corr = (xy, mn)

        R = self._opt_matrix("R_xyz2lmap.csv", (3, 3))
        t = self._opt_matrix("t_xyz2lmap.csv", (3,))

        if R is not None and t is not None:
            A, tt = R[:2, :2], t[:2]
            if swap_mn:
                A, tt = A[::-1], tt[::-1]
            sc = np.sqrt(abs(np.linalg.det(A)))
            direct = Similarity2D(1.0, A, tt)
            if corr is None:
                if sc > 0.5:  # assume R already carries the pixel scale
                    return Similarity2D(sc, A / sc, tt), "R/t_xyz2lmap.csv"
            else:
                err = np.abs(direct.apply(corr[0]) - corr[1]).max()
                if err < 2.0:
                    return Similarity2D(sc, A / sc, tt), "R/t_xyz2lmap.csv (checked against map_local_to_xyz.csv)"
                # R is a pure rotation: take handedness from R, scale from the correspondences
                sim = _fit_similarity(corr[0], corr[1], int(np.sign(np.linalg.det(A))) or -1)
                return sim, "map_local_to_xyz.csv (handedness from R_xyz2lmap.csv)"

        if corr is not None:
            # A right-handed ground frame (z up) seen from above maps to image
            # (col, row-down) with a reflection.
            return _fit_similarity(corr[0], corr[1], -1), "map_local_to_xyz.csv"
        raise FileNotFoundError(f"No calibration (map_local_to_xyz.csv or R/t_xyz2lmap.csv) in {self.folder}")

    def xyz_to_llh(self, xyz: np.ndarray):
        """Approximate (lat, lon) in degrees via the ESD frame (local flat-earth)."""
        if self.ref_llh is None:
            return None
        R = self.R_xyz2esd if self.R_xyz2esd is not None else np.diag([1.0, -1.0, -1.0])
        t = self.t_xyz2esd if self.t_xyz2esd is not None else np.zeros(3)
        e, s_, _ = R @ np.asarray(xyz, float) + t
        lat0, lon0 = self.ref_llh[0], self.ref_llh[1]
        if abs(lat0) <= np.pi / 2 + 1e-6 and abs(lon0) <= np.pi + 1e-6:  # radians per the doc
            lat0, lon0 = np.degrees(lat0), np.degrees(lon0)
        Re = 6378137.0
        lat = lat0 + np.degrees(-s_ / Re)
        lon = lon0 + np.degrees(e / (Re * np.cos(np.radians(lat0))))
        return lat, lon


def find_map_folder(track_path: Path, scene: str) -> Path | None:
    """Look for a folder named after the scene near the track file."""
    track_path = Path(track_path).resolve()
    candidates = []
    for base in [track_path.parent, *list(track_path.parents)[:3]]:
        candidates += [base / scene, base / "maps" / scene, base / "map" / scene]
        if base.exists():
            candidates += [d / scene for d in base.iterdir() if d.is_dir()]
    for c in candidates:
        if (c / "map_local.png").exists():
            return c
    return None
