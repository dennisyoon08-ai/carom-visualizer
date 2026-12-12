"""Generate a synthetic scene 'S0' in CAROM Air file format (for testing without the real data)."""
import argparse

from carom.synthetic import generate

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--out", default="demo_data")
ap.add_argument("--minutes", type=float, default=2.0)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
data, mdir = generate(a.out, a.minutes * 60, a.seed)
print(f"wrote {data} (+ .npy and index files) and map folder {mdir}")
print(f"next:  python visualize.py {data}")
