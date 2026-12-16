"""Grain size, KAM and boundary character of a .ctf file.

  python examples/quickstart.py path/to/map.ctf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ebsdkit import boundaries, cleanup, grains, local
from ebsdkit.io import ctf


def main() -> None:
  ap = argparse.ArgumentParser(description="Grain size, KAM and boundary character of a .ctf file.")
  ap.add_argument("ctf", type=Path)
  ap.add_argument("--threshold", type=float, default=15.0, help="grain boundary angle in degrees (default 15)")
  args = ap.parse_args()

  emap = ctf.load(args.ctf)
  labels = emap.as_map(cleanup.label_by_tolerance(emap, args.threshold).astype(float), fill=-1).astype(int)
  size = grains.planimetric_diameter(labels, emap.step_x, step_y_um=emap.step_y)
  print(f"grain size (planimetric): {size['diameter_um']:.2f} um from {size['n_labels']} grains")
  k = local.kam(emap)
  print(f"KAM: mean {np.nanmean(k):.3f} deg")
  char = boundaries.boundary_character(emap, high_angle_deg=args.threshold)
  print(f"high-angle boundary length fraction: {char['length_fraction_high']:.3f}")


if __name__ == "__main__":
  main()
