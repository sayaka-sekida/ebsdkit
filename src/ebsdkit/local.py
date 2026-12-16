"""Local misorientation (KAM).

- **KAM** (Kernel Average Misorientation): the mean misorientation between each point and the points of a
  given neighbour shell. The default is the **average over the 3rd-nearest
  shell**, including only points with a **misorientation of 3 degrees or less** in the mean.

The shape of the neighbour shell depends on the grid type. On a square grid distances are counted as
Chebyshev distance; on a hexagonal grid as **hexagonal distance in axial coordinates**. Treating a hexagonal
grid as square distorts the shell from the 2nd neighbours on and shifts the KAM values.

**Cleanup lowers KAM.** Filled-in points are made from the surrounding orientations, which smooths local
orientation changes. For quantitative discussion, report values both before and after cleanup.
"""

from __future__ import annotations

import numpy as np

from .orientation import (
  euler_to_quaternion,
  misorientation_angle_by_phase,
)
from .types import EbsdMap

DEFAULT_ORDER = 3
DEFAULT_MAX_DEG = 3.0


def _axial_coords(emap: EbsdMap) -> tuple[np.ndarray, np.ndarray]:
  """Return the grid coordinates of each point.

  Square grids use (row, col) as is; hexagonal grids are converted to axial coordinates (q, r). In axial
  coordinates the hexagonal distance is `(|dq| + |dq+dr| + |dr|) / 2`, which gives the correct shell shape.
  """
  lengths = emap.row_lengths
  rows = np.repeat(np.arange(emap.nrows), lengths)
  cols = np.concatenate([np.arange(int(n)) for n in lengths])
  if emap.grid == "square":
    return rows, cols
  q = cols - (rows - (rows & 1)) // 2
  return rows, q


def _shell_offsets(order: int, grid: str) -> list[tuple[int, int]]:
  """List of offsets of the neighbour shell at distance exactly `order`."""
  offsets: list[tuple[int, int]] = []
  span = range(-order, order + 1)
  for d_row in span:
    for d_col in span:
      if grid == "square":
        distance = max(abs(d_row), abs(d_col))
      else:
        distance = (abs(d_col) + abs(d_col + d_row) + abs(d_row)) // 2
      if distance == order:
        offsets.append((d_row, d_col))
  return offsets


def _neighbour_indices(emap: EbsdMap, order: int) -> tuple[np.ndarray, np.ndarray]:
  """Return the pairs of points on the neighbour shell (index of the centre, index of the neighbour)."""
  rows, cols = _axial_coords(emap)
  starts, lengths = emap.row_starts, emap.row_lengths

  lookup = np.full((emap.nrows, emap.max_cols), -1, dtype=np.int64)
  for row in range(emap.nrows):
    n = int(lengths[row])
    lookup[row, :n] = starts[row] + np.arange(n)

  centre_list, neighbour_list = [], []
  index = np.arange(emap.n_points)
  for d_row, d_col in _shell_offsets(order, emap.grid):
    target_row = rows + d_row
    if emap.grid == "square":
      target_col = cols + d_col
    else:
      target_col = (cols + d_col) + (target_row - (target_row & 1)) // 2
    ok = (target_row >= 0) & (target_row < emap.nrows) & (target_col >= 0)
    ok &= target_col < emap.max_cols
    if not ok.any():
      continue
    found = lookup[target_row[ok], target_col[ok]]
    valid = found >= 0
    centre_list.append(index[ok][valid])
    neighbour_list.append(found[valid])

  if not centre_list:
    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
  return np.concatenate(centre_list), np.concatenate(neighbour_list)


def kam(emap: EbsdMap, *, order: int = DEFAULT_ORDER, max_deg: float = DEFAULT_MAX_DEG,
        same_phase_only: bool = True) -> np.ndarray:
  """Return the KAM of each point [degrees]. NaN for points with no valid neighbours.

  Args:
    emap: the map.
    order: order of the neighbour shell. The paper's default is 3 (average over the 3rd-nearest shell).
    max_deg: pairs with a misorientation above this are not included in the mean (to exclude boundaries).
      The paper uses 3 degrees.
    same_phase_only: whether to exclude pairs of different phases.
  """
  centre, neighbour = _neighbour_indices(emap, order)
  if centre.size == 0:
    return np.full(emap.n_points, np.nan)

  keep = emap.indexed[centre] & emap.indexed[neighbour]
  if same_phase_only:
    keep &= emap.phase[centre] == emap.phase[neighbour]
  centre, neighbour = centre[keep], neighbour[keep]

  q = euler_to_quaternion(emap.euler)
  angles = np.rad2deg(misorientation_angle_by_phase(
    q, emap.phase, emap.laue_by_phase, centre, neighbour))

  within = np.isfinite(angles) & (angles <= max_deg)
  centre, angles = centre[within], angles[within]

  total = np.zeros(emap.n_points)
  count = np.zeros(emap.n_points, dtype=np.int64)
  np.add.at(total, centre, angles)
  np.add.at(count, centre, 1)

  out = np.full(emap.n_points, np.nan)
  has = count > 0
  out[has] = total[has] / count[has]
  return out

