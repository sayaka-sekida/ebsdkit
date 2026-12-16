"""Segmentation into grains on the measurement grid (the building block of cleanup).

Provides the pairs of neighbouring points (including hexagonal grids) and the segmentation into regions
connected by misorientations below a tolerance angle (`label_by_tolerance`). The default tolerance of
2 degrees is the default `Grain Tolerance Angle` of **Grain Dilation** in TSL OIM Analysis, and many papers
use this value.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .orientation import (
  SUPPORTED_LAUE_GROUPS,
  euler_to_quaternion,
  misorientation_angle_by_phase,
)
from .types import EbsdMap

GRAIN_TOLERANCE_DEG = 2.0
def _neighbour_index_pairs(emap: EbsdMap) -> tuple[np.ndarray, np.ndarray]:
  """Return the pairs of indices of neighbouring points on the grid.

  On a hexagonal grid, neighbours across rows are not "directly above" but in two diagonal directions.
  Because even rows are offset by half a step, both the same column and the preceding column of the
  adjacent row are neighbours.
  """
  starts, lengths = emap.row_starts, emap.row_lengths
  a_list, b_list = [], []

  for row in range(emap.nrows):
    n = int(lengths[row])
    if n > 1:
      base = starts[row] + np.arange(n - 1)
      a_list.append(base)
      b_list.append(base + 1)

    if row + 1 >= emap.nrows:
      continue
    n_next = int(lengths[row + 1])

    if emap.grid == "square":
      offsets = (0,)
    elif row % 2 == 0:
      offsets = (-1, 0)
    else:
      offsets = (0, 1)

    cols = np.arange(n)
    for offset in offsets:
      target = cols + offset
      ok = (target >= 0) & (target < n_next)
      if ok.any():
        a_list.append(starts[row] + cols[ok])
        b_list.append(starts[row + 1] + target[ok])

  return np.concatenate(a_list), np.concatenate(b_list)


def label_by_tolerance(emap: EbsdMap, tolerance_deg: float = GRAIN_TOLERANCE_DEG) -> np.ndarray:
  """Divide the points into "regions connected by misorientations below the tolerance angle" (1-D grain numbers).

  Non-indexed points get -1. `grains.label_grains` is for rectangular maps; this one is for the measurement
  grid (including hexagonal).

  **Points of phases whose symmetry operators are not implemented also get -1.** For those phases the
  misorientation cannot be computed and they cannot be divided into grains, so it is better to show "not
  measurable" than to count them as grains (substituting cubic symmetry would make boundaries vanish and
  join grains together).
  """
  q = euler_to_quaternion(emap.euler)
  a_idx, b_idx = _neighbour_index_pairs(emap)

  indexed = emap.indexed
  pair = indexed[a_idx] & indexed[b_idx] & (emap.phase[a_idx] == emap.phase[b_idx])
  a_idx, b_idx = a_idx[pair], b_idx[pair]
  angles = np.rad2deg(misorientation_angle_by_phase(
    q, emap.phase, emap.laue_by_phase, a_idx, b_idx))
  same = np.isfinite(angles) & (angles < tolerance_deg)

  n = emap.n_points
  graph = coo_matrix((np.ones(int(same.sum())), (a_idx[same], b_idx[same])), shape=(n, n))
  _, labels = connected_components(graph, directed=False)

  usable = np.isin(emap.phase, [pid for pid, laue in emap.laue_by_phase.items()
                                if laue in SUPPORTED_LAUE_GROUPS])
  return np.where(indexed & usable, labels, -1)

