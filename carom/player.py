"""Interactive bird's-eye player for a CAROM Air track (matplotlib)."""
from __future__ import annotations

import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import Patch, Polygon
from matplotlib.path import Path as MplPath
from matplotlib.widgets import Slider, Button

from .geometry import footprints, heading_deg
from .io import SceneMap, Track
from .schema import (D, FPS, VEHICLE_TYPE, VEHICLE_GROUP, GROUP_ORDER, HEADING_FLAG,
                     MOTION_FLAG, DETECTOR_TYPE, ESTIMATOR_TYPE)

# Palette: first three categorical slots (validated all-pairs) + a one-hue blue ramp.
GROUP_COLOR = {"Car": "#257de0", "Truck / bus": "#f47230", "Two-wheeler": "#00b894"}
SPEED_CMAP = LinearSegmentedColormap.from_list(
    "speed_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
SELECT_COLOR = "#ec4647"
INK, INK2, SURFACE = "#191919", "#666666", "#ffffff"

HELP = """\
Keys:  space play/pause   <- / -> step 1 frame   shift+<- / -> step 1 s
       up / down playback speed   home / end jump   c color by type/speed
       t trails   v velocity arrows   l ID labels   f follow selected
       esc deselect   s save PNG   h help
Mouse: click a vehicle to inspect it; toolbar zoom/pan works as usual."""


class Projector:
    """World (x, y) meters -> plot coordinates (map pixels if a map is loaded)."""

    def __init__(self, scene_map: SceneMap | None):
        self.map = scene_map

    def __call__(self, xy):
        xy = np.asarray(xy, float)
        return self.map.xy2px.apply(xy.reshape(-1, 2)).reshape(xy.shape) if self.map else xy

    def inverse(self, p):
        p = np.asarray(p, float)
        return self.map.xy2px.inverse(p.reshape(-1, 2)).reshape(p.shape) if self.map else p

    @property
    def scale(self):  # plot units per meter
        return self.map.xy2px.px_per_m if self.map else 1.0


class Player:
    def __init__(self, track: Track, scene_map: SceneMap | None = None, *, trail_s: float = 3.0,
                 interactive: bool = True, show_axes: bool = False, start: int | None = None,
                 select: int | None = None, color_mode: str = "type"):
        self.track, self.map, self.proj = track, scene_map, Projector(scene_map)
        self.interactive = interactive
        self.frame = track.first_frame if start is None else int(start)
        self.playing = False
        self.rate = 1.0
        self.color_mode = color_mode
        self.show_trails, self.show_vel, self.show_labels = True, True, True
        self.follow = False
        self.trail_frames = int(trail_s * FPS)
        self.selected: int | None = None
        self._rows_now = np.empty((0, D.NCOLS))
        self._last_tick = None
        self.show_axes = show_axes
        self._speed_max = max(float(np.percentile(track.speed, 99.5)) if len(track.speed) else 1, 5.0)
        self._build_figure()
        if select is not None:
            self._set_selected(int(select))
        self.draw()

    # ------------------------------------------------------------------ layout
    def _build_figure(self):
        plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9})
        self.fig = plt.figure(figsize=(15, 8.6), facecolor=SURFACE)
        try:
            self.fig.canvas.manager.set_window_title(f"CAROM Air viewer - {self.track.name}")
        except Exception:
            pass
        self.ax = self.fig.add_axes([0.01, 0.09, 0.63, 0.86])
        self.ax_info = self.fig.add_axes([0.66, 0.43, 0.33, 0.52])
        self.ax_spd = self.fig.add_axes([0.695, 0.135, 0.29, 0.22])
        for a in (self.ax_info,):
            a.axis("off")

        ax = self.ax
        if self.map is not None:
            ax.imshow(self.map.image, interpolation="bilinear", zorder=0)
            ax.set_xlim(0, self.map.image.shape[1])
            ax.set_ylim(self.map.image.shape[0], 0)
        else:
            p = self.track.pos[:, :2]
            pad = 10
            ax.set_xlim(p[:, 0].min() - pad, p[:, 0].max() + pad)
            ax.set_ylim(p[:, 1].min() - pad, p[:, 1].max() + pad)
            ax.set_facecolor("#f4f4f4")
            ax.grid(color="#e7e7e7", lw=0.6)
            ax.set_xlabel("x (m)", color=INK2)
            ax.set_ylabel("y (m)", color=INK2)
        ax.set_aspect("equal")
        if self.map is not None:
            ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#c2c2c2")

        if self.show_axes:
            self._draw_ground_axes()

        self.trails = LineCollection([], linewidths=1.6, zorder=2, capstyle="round")
        self.sel_path = LineCollection([], linewidths=1.2, colors=[to_rgba(SELECT_COLOR, 0.55)],
                                       linestyles="--", zorder=2)
        self.boxes = PolyCollection([], edgecolors="white", linewidths=0.8, zorder=3)
        self.fronts = LineCollection([], colors="white", linewidths=2.0, zorder=4)
        self.vel = LineCollection([], colors=[to_rgba(INK, 0.75)], linewidths=1.0, zorder=4)
        self.sel_patch = Polygon(np.zeros((4, 2)), closed=True, fill=False, ec=SELECT_COLOR, lw=2.4,
                                 zorder=5, visible=False)
        for art in (self.trails, self.sel_path, self.boxes, self.fronts, self.vel):
            ax.add_collection(art)
        ax.add_patch(self.sel_patch)
        self.labels: list = []
        self.title = ax.set_title("", loc="left", color=INK, fontsize=11, pad=6)
        self.legend = None
        self.cbar = None
        self._update_legend()

        # speed panel
        a = self.ax_spd
        a.set_facecolor(SURFACE)
        for k in ("top", "right"):
            a.spines[k].set_visible(False)
        for k in ("left", "bottom"):
            a.spines[k].set_color("#c2c2c2")
        a.tick_params(colors=INK2, labelsize=8)
        a.grid(color="#e7e7e7", lw=0.6)
        a.set_xlabel("track time (s)", color=INK2)
        a.set_ylabel("speed (m/s)", color=INK2)
        (self.spd_line,) = a.plot([], [], color="#257de0", lw=2)
        (self.spd_pred,) = a.plot([], [], ls="none", marker="o", ms=3, color="#f2a600")
        self.spd_cursor = a.axvline(0, color=INK2, lw=1, ls=":")
        (self.spd_dot,) = a.plot([], [], "o", ms=8, color="#257de0", mec="white", mew=2)
        self.spd_title = a.set_title("", loc="left", color=INK, fontsize=10)
        a.set_visible(False)

        self.info = self.ax_info.text(0, 1, "", va="top", ha="left", family="monospace",
                                      fontsize=8.6, color=INK, transform=self.ax_info.transAxes)
        self.ax_info.text(0, 0, self._static_info(), va="bottom", ha="left", family="monospace",
                          fontsize=8.6, color=INK2, transform=self.ax_info.transAxes)
        if self.interactive:
            self.fig.text(0.66, 0.012, "space play/pause   ←/→ frame   shift+←/→ 1 s   "
                          "↑/↓ speed   home/end\nc color   t trails   v velocity   l labels   "
                          "f follow   esc deselect   s save PNG   click = inspect",
                          color=INK2, fontsize=8, va="bottom", linespacing=1.5)

        if self.interactive:
            sax = self.fig.add_axes([0.08, 0.025, 0.50, 0.03])
            self.slider = Slider(sax, "", self.track.first_frame, self.track.last_frame,
                                 valinit=self.frame, valstep=1, color="#84b9f3")
            self.slider.valtext.set_visible(False)
            self.slider.on_changed(self._on_slider)
            bax = self.fig.add_axes([0.01, 0.018, 0.06, 0.045])
            self.btn = Button(bax, "Play", color="#efefef", hovercolor="#cce3fd")
            self.btn.on_clicked(lambda _e: self.toggle_play())
            self.status = self.fig.text(0.59, 0.03, "", color=INK2, fontsize=9)
            self.fig.canvas.mpl_connect("key_press_event", self._on_key)
            self.fig.canvas.mpl_connect("button_press_event", self._on_click)
            self.slider.drawon = False  # we blit it ourselves
            self.timer = self.fig.canvas.new_timer(interval=15)
            self.timer.add_callback(self._tick)
            self.timer.start()
            # Blitting: the map and other static parts are cached after each full draw;
            # per-frame updates only redraw the artists below.
            self._bg = None
            self._full = True
            self._animated = [self.trails, self.sel_path, self.boxes, self.fronts, self.vel, self.sel_patch,
                              self.title, self.info, self.spd_line, self.spd_pred, self.spd_cursor,
                              self.spd_dot, self.status]
            for a in self._animated:
                a.set_animated(True)
            self.fig.canvas.mpl_connect("draw_event", self._on_draw)
            print(HELP)

    # ------------------------------------------------------------------ blitting
    def _on_draw(self, _event):
        cv = self.fig.canvas
        self._bg = cv.copy_from_bbox(self.fig.bbox)
        self._draw_animated()

    def _draw_animated(self, with_info=True):
        for a in self._animated + self.labels:
            if a is self.info and not with_info:
                continue
            if not a.get_visible() or (a.axes is not None and not a.axes.get_visible()):
                continue
            self.fig.draw_artist(a)
        self.fig.draw_artist(self.slider.ax)

    def _refresh(self):
        if not self.interactive:
            return
        cv = self.fig.canvas
        if self._full or self._bg is None or self.follow:
            self._full = False
            cv.draw_idle()
            return
        if getattr(self, "_info_dirty", True):
            cv.restore_region(self._bg)
            self._draw_animated()
        else:
            # leave the (unchanged) info panel in the buffer; restore everything else
            W, H = self.fig.bbox.width, self.fig.bbox.height
            ib = self.ax_info.bbox
            cv.restore_region(self._bg, bbox=(0, 0, ib.x0, H), xy=(0, 0))
            cv.restore_region(self._bg, bbox=(ib.x0, 0, W, ib.y0), xy=(ib.x0, 0))
            self._draw_animated(with_info=False)
        self._info_dirty = False
        cv.blit(self.fig.bbox)

    def save_png(self, name):
        for a in self._animated + self.labels if self.interactive else []:
            a.set_animated(False)
        self.fig.savefig(name, dpi=150)
        for a in self._animated + self.labels if self.interactive else []:
            a.set_animated(True)
        self._full = True
        self._refresh()

    def _draw_ground_axes(self):
        o = self.proj([0.0, 0.0])
        for d, c, n in (([10.0, 0.0], "#ec4647", "x"), ([0.0, 10.0], "#008a17", "y")):
            e = self.proj(d)
            self.ax.annotate("", e, o, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.5), zorder=6)
            self.ax.text(*e, f" {n}", color=c, fontsize=12, weight="bold", zorder=6)
        self.ax.plot(*o, "o", color="white", mec=INK, ms=6, zorder=6)

    def _update_legend(self):
        self._full = True
        if self.legend:
            self.legend.remove()
            self.legend = None
        if self.cbar:
            self.cbar.remove()
            self.cbar = None
        if self.color_mode == "type":
            present = sorted({VEHICLE_GROUP.get(int(t), "Car") for t in np.unique(self.track.vtype)},
                             key=GROUP_ORDER.index)
            handles = [Patch(fc=GROUP_COLOR[g], ec="white", label=g) for g in present]
            handles.append(Patch(fc=to_rgba("#999999", 0.35), ec="#666666", ls="--", label="predicted (not seen)"))
            self.legend = self.ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=8.5,
                                         facecolor=SURFACE, edgecolor="#e7e7e7", labelcolor=INK)
        else:
            sm = plt.cm.ScalarMappable(cmap=SPEED_CMAP, norm=plt.Normalize(0, self._speed_max))
            cax = self.ax.inset_axes([0.70, 0.95, 0.27, 0.02])
            self.cbar = self.fig.colorbar(sm, cax=cax, orientation="horizontal")
            self.cbar.set_label("speed (m/s)", color=INK, fontsize=8)
            self.cbar.ax.tick_params(labelsize=7, colors=INK)
            self.cbar.outline.set_edgecolor("#c2c2c2")

    # ------------------------------------------------------------------ drawing
    def draw(self):
        tr, f = self.track, self.frame
        rows = tr.data[tr.frame_slice(f)]
        self._rows_now = rows
        n = len(rows)

        corners = self.proj(footprints(rows)) if n else np.zeros((0, 4, 2))
        pred = rows[:, D.PREDICTION] > 0 if n else np.zeros(0, bool)
        if self.color_mode == "type":
            fc = np.array([to_rgba(GROUP_COLOR[VEHICLE_GROUP.get(int(t), "Car")]) for t in rows[:, D.VTYPE]]) \
                if n else np.zeros((0, 4))
        else:
            sp = np.hypot(rows[:, D.VEL.start], rows[:, D.VEL.start + 1]) if n else np.zeros(0)
            fc = SPEED_CMAP(np.clip(sp / self._speed_max, 0, 1)) if n else np.zeros((0, 4))
        if n:
            fc[:, 3] = np.where(pred, 0.35, 0.92)
        self.boxes.set_verts(list(corners))
        self.boxes.set_facecolors(fc)
        self.boxes.set_linestyles(["--" if p else "-" for p in pred])
        self.fronts.set_segments([c[1:3] for c in corners])

        # velocity arrows: where the vehicle will be in 1 s
        if self.show_vel and n:
            c = rows[:, D.POS][:, :2]
            v = rows[:, D.VEL][:, :2]
            self.vel.set_segments(list(np.stack([self.proj(c), self.proj(c + v)], 1)))
        else:
            self.vel.set_segments([])

        # trails
        segs, cols = [], []
        if self.show_trails and n:
            for r in rows:
                idx = tr.vehicle_rows(int(r[D.VID]))
                fr = tr.frame[idx]
                i1 = np.searchsorted(fr, f, side="right")
                i0 = np.searchsorted(fr, f - self.trail_frames)
                if i1 - i0 >= 2:
                    pts = self.proj(tr.pos[idx[i0:i1], :2])
                    segs.append(pts)
                    cols.append(to_rgba(GROUP_COLOR[VEHICLE_GROUP.get(int(r[D.VTYPE]), "Car")]
                                        if self.color_mode == "type" else "#1757ac", 0.55))
        self.trails.set_segments(segs)
        self.trails.set_colors(cols if cols else "none")

        # labels (pooled Text artists)
        need = n if self.show_labels else 0
        while len(self.labels) < need:
            self.labels.append(self.ax.text(0, 0, "", fontsize=7.5, color=INK, ha="left", va="bottom",
                                            zorder=6, clip_on=True,
                                            bbox=dict(boxstyle="square,pad=0.1", fc=(1, 1, 1, 0.7), ec="none"),
                                            animated=self.interactive))
        for i, t in enumerate(self.labels):
            if i < need:
                c = corners[i]
                t.set_position((c[:, 0].max(), c[:, 1].min()))
                t.set_text(str(int(rows[i, D.VID])))
                t.set_visible(True)
            else:
                t.set_visible(False)

        self._draw_selection()
        t_s = (f - tr.first_frame) / FPS
        ttl = f"{tr.name}   frame {f}   t = {t_s:7.2f} s   vehicles: {n}"
        orig = tr.original_frame(f)
        if orig:
            ttl += f"   (original file {orig[0]}, image {orig[1]})"
        if self.map is None:
            ttl += "   (no map found: plotting in ground XY meters)"
        if getattr(tr, "synthetic", False):
            ttl += "   [SYNTHETIC demo data]"
        self.title.set_text(ttl)
        now = time.perf_counter()
        if not self.playing or now - getattr(self, "_info_t", 0) > 0.2:  # text is costly; 5 Hz while playing
            self._info_t = now
            self._update_info()
            self._info_dirty = True
        if self.interactive:
            self.status.set_text(f"{'playing' if self.playing else 'paused'}  x{self.rate:g}")
            if int(self.slider.val) != f:
                self.slider.eventson = False
                self.slider.set_val(f)
                self.slider.eventson = True
            self._refresh()

    def _draw_selection(self):
        tr = self.track
        if self.selected is None:
            self.sel_patch.set_visible(False)
            self.sel_path.set_segments([])
            return
        idx = tr.vehicle_rows(self.selected)
        if not len(idx):
            self.selected = None
            return self._draw_selection()
        self.sel_path.set_segments([self.proj(tr.pos[idx, :2])])
        now = np.flatnonzero(self._rows_now[:, D.VID] == self.selected) if len(self._rows_now) else []
        if len(now):
            c = self.proj(footprints(self._rows_now[now]))[0]
            self.sel_patch.set_xy(c)
            self.sel_patch.set_visible(True)
            if self.follow:
                cx, cy = c.mean(0)
                x0, x1 = self.ax.get_xlim()
                y0, y1 = self.ax.get_ylim()
                w, h = (x1 - x0) / 2, (y1 - y0) / 2
                self.ax.set_xlim(cx - w, cx + w)
                self.ax.set_ylim(cy - h, cy + h)
        else:
            self.sel_patch.set_visible(False)
        # speed panel cursor
        t = (self.frame - tr.first_frame) / FPS
        self.spd_cursor.set_xdata([t, t])
        fr = tr.frame[idx]
        j = np.searchsorted(fr, self.frame)
        if j < len(fr) and fr[j] == self.frame:
            self.spd_dot.set_data([t], [tr.speed[idx[j]]])
        else:
            self.spd_dot.set_data([], [])

    def _set_selected(self, vid):
        self.selected = vid
        self._full = True  # speed axes change: needs a full redraw
        tr, a = self.track, self.ax_spd
        a.set_visible(vid is not None)
        if vid is None:
            return
        idx = tr.vehicle_rows(vid)
        t = (tr.frame[idx] - tr.first_frame) / FPS
        sp = tr.speed[idx]
        pr = tr.data[idx, D.PREDICTION] > 0
        self.spd_line.set_data(t, sp)
        self.spd_pred.set_data(t[pr], sp[pr])
        a.set_xlim(t.min() - 0.5, t.max() + 0.5)
        a.set_ylim(0, max(sp.max() * 1.15, 2))
        vt = int(np.bincount(tr.vtype[idx]).argmax())
        self.spd_title.set_text(f"Speed of vehicle {vid} ({VEHICLE_TYPE.get(vt, vt)}); dots = predicted")

    def _update_info(self):
        tr = self.track
        lines = []
        if self.selected is not None:
            idx = np.flatnonzero(self._rows_now[:, D.VID] == self.selected) if len(self._rows_now) else []
            allrows = tr.vehicle_rows(self.selected)
            span = (tr.frame[allrows[0]] - tr.first_frame) / FPS, (tr.frame[allrows[-1]] - tr.first_frame) / FPS
            lines += [f"VEHICLE {self.selected}", "-" * 46]
            if len(idx):
                r = self._rows_now[idx[0]]
                sp = float(np.hypot(r[D.VEL.start], r[D.VEL.start + 1]))
                L, W, H = r[D.DIM]
                pc = r[D.POS_COV].reshape(3, 3)
                lines += [
                    f"type        {VEHICLE_TYPE.get(int(r[D.VTYPE]), int(r[D.VTYPE]))}",
                    f"size L/W/H  {L:.2f} / {W:.2f} / {H:.2f} m",
                    f"position    x {r[D.POS.start]:8.2f}  y {r[D.POS.start + 1]:8.2f} m",
                    f"pos std     {np.sqrt(max(pc[0, 0], 0)):.2f} / {np.sqrt(max(pc[1, 1], 0)):.2f} m",
                    f"speed       {sp:.2f} m/s = {sp * 3.6:.1f} km/h = {sp * 2.23694:.1f} mph",
                    f"heading     {heading_deg(r[None])[0]:7.1f} deg (from +x, CCW)",
                    f"observed    {'yes' if r[D.PREDICTION] == 0 else f'NO, predicted x{int(r[D.PREDICTION])}'}",
                    f"detector    {DETECTOR_TYPE.get(int(r[D.DETECTOR]), int(r[D.DETECTOR]))}",
                    f"estimator   {ESTIMATOR_TYPE.get(int(r[D.ESTIMATOR]), int(r[D.ESTIMATOR]))}",
                    f"heading src {HEADING_FLAG.get(int(r[D.HEADING_FLAG]), int(r[D.HEADING_FLAG]))}",
                    f"motion src  {MOTION_FLAG.get(int(r[D.MOTION_FLAG]), int(r[D.MOTION_FLAG]))}",
                ]
                if self.map is not None:
                    ll = self.map.xyz_to_llh(r[D.POS])
                    if ll:
                        lines.append(f"lat/lon     {ll[0]:.6f}, {ll[1]:.6f} (approx.)")
            else:
                lines.append("(not in view on this frame)")
            lines.append(f"in track    {span[0]:.1f} s to {span[1]:.1f} s ({len(allrows)} frames)")
        else:
            lines += ["Click a vehicle to inspect it and plot its speed."]
        self.info.set_text("\n".join(lines))

    def _static_info(self) -> str:
        tr = self.track
        lines = ["TRACK", "-" * 46,
                 f"scene/track {tr.scene} / {tr.track_id}",
                 f"frames      {tr.first_frame}..{tr.last_frame} ({tr.duration_s / 60:.1f} min @ {FPS} fps)",
                 f"vehicles    {len(tr.vehicle_ids())} unique IDs, {len(tr.data):,} state rows"]
        if self.map is not None:
            lines.append(f"map         {self.map.name}, {self.map.xy2px.px_per_m:.2f} px/m")
        return "\n".join(lines)

    # ------------------------------------------------------------------ events
    def goto(self, f):
        self.frame = int(np.clip(f, self.track.first_frame, self.track.last_frame))
        self.draw()

    def toggle_play(self):
        self.playing = not self.playing
        self._last_tick = time.perf_counter()
        if self.frame >= self.track.last_frame and self.playing:
            self.frame = self.track.first_frame
        self.btn.label.set_text("Pause" if self.playing else "Play")
        self._full = True  # button label is not blitted
        self.draw()

    def _tick(self):
        if not self.playing:
            return
        now = time.perf_counter()
        dt = now - (self._last_tick or now)
        self._last_tick = now
        self._acc = getattr(self, "_acc", 0.0) + dt * FPS * self.rate
        step = int(self._acc)
        if step <= 0:
            return
        self._acc -= step
        if self.frame + step > self.track.last_frame:
            self.frame = self.track.last_frame
            self.toggle_play()
            return
        self.goto(self.frame + step)

    def _on_slider(self, val):
        self.goto(int(val))

    def _on_key(self, e):
        k = e.key
        if k == " ":
            self.toggle_play()
        elif k == "right":
            self.goto(self.frame + 1)
        elif k == "left":
            self.goto(self.frame - 1)
        elif k == "shift+right":
            self.goto(self.frame + round(FPS))
        elif k == "shift+left":
            self.goto(self.frame - round(FPS))
        elif k == "up":
            self.rate = min(self.rate * 2, 16)
            self.draw()
        elif k == "down":
            self.rate = max(self.rate / 2, 0.125)
            self.draw()
        elif k == "home":
            self.goto(self.track.first_frame)
        elif k == "end":
            self.goto(self.track.last_frame)
        elif k == "c":
            self.color_mode = "speed" if self.color_mode == "type" else "type"
            self._update_legend()
            self.draw()
        elif k == "t":
            self.show_trails = not self.show_trails
            self.draw()
        elif k == "v":
            self.show_vel = not self.show_vel
            self.draw()
        elif k == "l":
            self.show_labels = not self.show_labels
            self.draw()
        elif k == "f":
            self.follow = not self.follow
            self.draw()
        elif k == "escape":
            self._set_selected(None)
            self.draw()
        elif k == "s":
            name = f"{self.track.name}_frame{self.frame}.png"
            self.save_png(name)
            print(f"[carom] saved {name}")
        elif k == "h":
            print(HELP)

    def _on_click(self, e):
        if e.inaxes is not self.ax or e.button != 1:
            return
        tb = getattr(self.fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return  # zoom/pan active
        rows = self._rows_now
        if not len(rows):
            return
        corners = self.proj(footprints(rows))
        hit = None
        for i, c in enumerate(corners):
            if MplPath(c).contains_point((e.xdata, e.ydata)):
                hit = i
                break
        if hit is None:  # nearest center within 4 m
            ctr = corners.mean(1)
            d = np.hypot(ctr[:, 0] - e.xdata, ctr[:, 1] - e.ydata) / self.proj.scale
            if d.min() < 4.0:
                hit = int(d.argmin())
        self._set_selected(int(rows[hit, D.VID]) if hit is not None else None)
        self.draw()


def export_video(player: Player, out: str, start: int, end: int, step: int = 1, fps: float = FPS):
    """Render frames [start, end] to an .mp4 (needs ffmpeg) or .gif."""
    from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
    frames = list(range(start, end + 1, step))

    def upd(f):
        player.frame = f
        player.draw()
        return []

    anim = FuncAnimation(player.fig, upd, frames=frames, blit=False)
    if out.lower().endswith(".gif"):
        writer = PillowWriter(fps=min(fps / step, 30))
    else:
        if not FFMpegWriter.isAvailable():
            raise RuntimeError("ffmpeg not found on PATH: install it or export to .gif instead")
        writer = FFMpegWriter(fps=fps / step, bitrate=6000)
    t0 = time.perf_counter()
    anim.save(out, writer=writer, dpi=110,
              progress_callback=lambda i, n: print(f"\r[carom] rendering {i + 1}/{n}", end="") if i % 25 == 0 else None)
    print(f"\n[carom] wrote {out} ({len(frames)} frames, {time.perf_counter() - t0:.0f} s)")
