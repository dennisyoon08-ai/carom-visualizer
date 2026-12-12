"""CAROM Air track viewer.

Examples
--------
  python visualize.py demo_data/tracks/S0_0_data.csv
  python visualize.py path/to/1000_8_data.npy --map path/to/maps/1000
  python visualize.py path/to/A2_0_data.csv --export A2_0.mp4 --start 0 --end 900
  python visualize.py path/to/1000_8_data.csv --check-map     # draw the XYZ axes on the map
  python visualize.py path/to/1000_8_data.csv --summary out/   # analysis figures + vehicle CSV
"""
import argparse
from pathlib import Path

from carom import Track, SceneMap, find_map_folder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="scene_track_data.csv or .npy")
    ap.add_argument("--index", help="scene_track_index file (default: found next to the data file)")
    ap.add_argument("--map", help="scene map folder containing map_local.png (default: searched nearby)")
    ap.add_argument("--no-map", action="store_true", help="plot in ground XY meters, without the map image")
    ap.add_argument("--swap-mn", action="store_true", help="treat the map (m, n) coordinates as (row, col)")
    ap.add_argument("--check-map", action="store_true", help="draw the ground x/y axes on the map")
    ap.add_argument("--start", type=int, help="first frame (export_image_ID)")
    ap.add_argument("--end", type=int, help="last frame for --export")
    ap.add_argument("--step", type=int, default=1, help="frame step for --export")
    ap.add_argument("--select", type=int, help="vehicle_ID to select at start")
    ap.add_argument("--color", choices=["type", "speed"], default="type", help="initial vehicle coloring")
    ap.add_argument("--trail", type=float, default=3.0, help="trail length in seconds")
    ap.add_argument("--export", help="write a .mp4 (needs ffmpeg) or .gif instead of opening a window")
    ap.add_argument("--snapshot", help="write one PNG of --start frame instead of opening a window")
    ap.add_argument("--summary", metavar="DIR", help="write analysis figures and a per-vehicle CSV to DIR")
    args = ap.parse_args()

    track = Track.load(args.data, args.index)
    print(f"[carom] {track.name}: {len(track.data):,} rows, {len(track.vehicle_ids())} vehicles, "
          f"frames {track.first_frame}..{track.last_frame}")

    scene_map = None
    if not args.no_map:
        folder = Path(args.map) if args.map else find_map_folder(Path(args.data), track.scene)
        if folder:
            scene_map = SceneMap(folder, swap_mn=args.swap_mn)
        else:
            print(f"[carom] no map folder named '{track.scene}' found; use --map to point at it")

    if args.summary:
        from carom.analysis import summary_figures
        for p in summary_figures(track, scene_map, Path(args.summary)):
            print(f"[carom] wrote {p}")
        return

    headless = bool(args.export or args.snapshot)
    if headless:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from carom.player import Player, export_video

    player = Player(track, scene_map, trail_s=args.trail, interactive=not headless,
                    show_axes=args.check_map, start=args.start, select=args.select, color_mode=args.color)
    if args.snapshot:
        player.fig.savefig(args.snapshot, dpi=130)
        print(f"[carom] wrote {args.snapshot}")
    elif args.export:
        start = track.first_frame if args.start is None else args.start
        end = track.last_frame if args.end is None else args.end
        export_video(player, args.export, start, end, args.step)
    else:
        plt.show()


if __name__ == "__main__":
    main()
