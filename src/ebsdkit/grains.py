"""Grain segmentation and grain size.

Cuts grains out of an orientation map and gives the grain size by the two definitions used in papers.

- **Planimetric method** (transformed microstructures, etc.): count the number of grains N in the area,
  `A = XY/N`, `dn = sqrt(A)`. The JIS nominal grain size.
- **Intercept method** (heavily deformed material, etc.): the mean intercept length from the intersections of
  test lines with boundaries. Grain thickness dt from lines parallel to ND, grain length dl from lines
  parallel to RD, `dR = 2/(1/dt + 1/dl)`.

The conversion is `dn = (2/sqrt(pi)) * l ≈ 1.128 l`. When discussing Hall-Petch, use the mean intercept
length l rather than dn.

**The boundary definition angle is an argument.** Published analyses use 2 / 5 / 15 / 20 / 25 / 30 degrees, and
hiding the default would make them impossible to reproduce.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .orientation import cubic_symmetry_quaternions, misorientation_angle

HIGH_ANGLE_DEG = 15.0
MIN_RELIABLE_DEG = 2.0


def label_grains(q_map: np.ndarray, threshold_deg: float = HIGH_ANGLE_DEG) -> np.ndarray:
  """Divide an orientation map into grains.

  Neighbouring pixels with a misorientation below the threshold are joined into the same grain. Unlike simple
  connected-component labelling, the cut is made by **whether the orientation is continuous**, so a jump in
  orientation makes a separate grain even within the same phase.

  Args:
    q_map: quaternion map of orientations (ny, nx, 4). Invalid pixels are NaN.
    threshold_deg: misorientations of this angle or more are regarded as boundaries.

  Returns:
    Map of grain numbers (ny, nx). Invalid pixels are -1.
  """
  ny, nx = q_map.shape[:2]
  flat = q_map.reshape(-1, 4)
  valid = np.isfinite(flat).all(axis=1)
  sym = cubic_symmetry_quaternions()
  index = np.arange(ny * nx).reshape(ny, nx)

  rows: list[np.ndarray] = []
  cols: list[np.ndarray] = []
  for a_idx, b_idx in (
    (index[:, :-1].ravel(), index[:, 1:].ravel()),
    (index[:-1, :].ravel(), index[1:, :].ravel()),
  ):
    pair = valid[a_idx] & valid[b_idx]
    a_idx, b_idx = a_idx[pair], b_idx[pair]
    if a_idx.size == 0:
      continue
    angles = np.rad2deg(misorientation_angle(flat[a_idx], flat[b_idx], sym))
    same = angles < threshold_deg
    rows.append(a_idx[same])
    cols.append(b_idx[same])

  n_edges = sum(r.size for r in rows)
  graph = coo_matrix(
    (np.ones(n_edges), (np.concatenate(rows), np.concatenate(cols))) if n_edges
    else (np.empty(0), (np.empty(0, int), np.empty(0, int))),
    shape=(ny * nx, ny * nx))
  _, labels = connected_components(graph, directed=False)
  return np.where(valid, labels, -1).reshape(ny, nx)


def grain_areas(labels: np.ndarray, pixel_area_um2: float) -> dict[int, float]:
  """Grain number → area [µm²]."""
  ids, counts = np.unique(labels[labels >= 0], return_counts=True)
  return {int(i): float(c) * pixel_area_um2 for i, c in zip(ids, counts)}


def planimetric_diameter(labels: np.ndarray, step_um: float, *,
                         min_area_um2: float = 0.0, step_y_um: float | None = None) -> dict:
  """Nominal grain size by the planimetric method, `dn = sqrt(XY/N)`.

  Grains are counted following the JIS convention: 1 for a grain inside the area, 1/2 for a grain touching an
  edge, 1/4 for a grain touching a corner.

  **`min_area_um2` changes the result greatly.** Joining the orientation map as is, single-pixel grains can
  make up more than half of the count (while being only a few % of the area). What papers count is usually
  "distinct grains", not every connected component detected.

  **Both the weighted and the simple count are returned.** When the field of view is small relative to the
  grain size, many grains touch the edges, and the value can differ by about 20 % with and without weighting.
  Papers often do not say which was used, so the choice is left to the caller.

  **`step_y_um` is the row spacing.** On a hexagonal grid it is step_x·√3/2, so the pixel area is
  step_x·step_y. If omitted it equals step_um (square grid). Counting with step_x in both directions makes the
  area 2/√3 times and the nominal grain size about 1.075 times too large on a hexagonal grid.

  Returns:
    dict: diameter_um (weighted) / diameter_simple_um (simple count) /
      n_grains (weighted N) / n_labels (actual number of grains) / total_area_um2 / min_area_um2.
  """
  ny, nx = labels.shape
  on_edge = np.zeros(labels.shape, dtype=bool)
  on_edge[0, :] = on_edge[-1, :] = on_edge[:, 0] = on_edge[:, -1] = True
  on_corner = np.zeros(labels.shape, dtype=bool)
  on_corner[[0, 0, -1, -1], [0, -1, 0, -1]] = True

  sy = step_um if step_y_um is None else float(step_y_um)
  pixel_area = step_um * sy
  areas = grain_areas(labels, pixel_area)

  weight_sum = 0.0
  counted = 0
  for label, area in areas.items():
    if area < min_area_um2:
      continue
    mask = labels == label
    if (mask & on_corner).any():
      weight_sum += 0.25
    elif (mask & on_edge).any():
      weight_sum += 0.5
    else:
      weight_sum += 1.0
    counted += 1

  total = (nx * step_um) * (ny * sy)
  diameter = float(np.sqrt(total / weight_sum)) if weight_sum > 0 else float("nan")
  simple = float(np.sqrt(total / counted)) if counted else float("nan")
  return {
    "diameter_um": diameter,
    "diameter_simple_um": simple,
    "n_grains": weight_sum,
    "n_labels": counted,
    "total_area_um2": total,
    "min_area_um2": min_area_um2,
  }


def _test_lines(labels: np.ndarray, step_um: float, row_gap: float,
                hex_grid: bool) -> tuple[list[tuple[np.ndarray, float]], list[tuple[np.ndarray, float]]]:
  """Return the horizontal test lines (rows) and vertical test lines (columns) as (sequence of grain numbers, line length).

  On a hexagonal grid, vertical lines are formed separately from the even rows and from the odd rows that
  share the same x.
  """
  ny, nx = labels.shape
  horizontal = [(labels[r], (nx - 1) * step_um) for r in range(ny)]
  vertical: list[tuple[np.ndarray, float]] = []
  for c in range(nx):
    if hex_grid:
      for parity in (0, 1):
        col = labels[parity::2, c]
        vertical.append((col, max(col.size - 1, 0) * 2.0 * row_gap))
    else:
      vertical.append((labels[:, c], (ny - 1) * row_gap))
  return horizontal, vertical


def _count_on_lines(lines: list[tuple[np.ndarray, float]], count: str) -> tuple[int, float]:
  """Number of intersections on the test lines (or number of grains crossed), and the total line length.

  Invalid pixels (-1) are removed from the line and the rest closed up. If the same grain continues across
  the removed pixels, it is not counted as a boundary.
  """
  n, length = 0, 0.0
  for seq, seq_len in lines:
    seq = seq[seq >= 0]
    if seq.size == 0:
      continue
    if count == "grains":
      n += int(np.unique(seq).size)
    else:
      n += int((seq[1:] != seq[:-1]).sum())
    length += seq_len
  return n, length


def intercept_lengths(labels: np.ndarray, step_um: float,
                      step_y_um: float | None = None, nd_axis: str = "vertical",
                      hex_grid: bool = False, *, min_grain_area_um2: float = 0.0,
                      count: str = "boundaries") -> dict:
  """Mean intercept length by the intercept method.

  Counts how often the grain number changes along each row and column, and divides the total test-line
  length by the number of intersections. Grain thickness dt is obtained from lines parallel to ND (vertical
  lines), grain length dl from lines parallel to RD (horizontal lines), and they are combined as
  `dR = 2 / (1/dt + 1/dl)`. The length of vertical lines is counted with the row spacing `step_y_um`
  (step_um if omitted; step_x·√3/2 on a hexagonal grid).

  `nd_axis` says which direction of the map is the normal direction (ND) ("vertical", the default /
  "horizontal"). **The correspondence between the map axes and RD/ND can differ between scans.** For rolled
  material, check which one is ND from the grain shape (elongated along the rolling direction) and the texture
  before passing it.

  With `hex_grid=True` (the `as_map` of a hexagonal grid), vertical lines join **rows at the same x (every
  other row)**. On a hexagonal grid the even rows are offset by half a step, so following the same column
  number downwards makes the line zigzag left and right, crossing near-vertical boundaries in every row and
  counting the intercepts too short.

  **By default the length is divided by "the number of boundary crossings".** When the formula you compare with is
  `l = L/N` (N = number of grains crossed by the line), `count="grains"` counts the number of distinct grains
  per line (a grain entered and left several times counts once). `min_grain_area_um2` removes grains smaller
  than this from the lines and does not count them (e.g. misindexed grains of one to a few pixels). If the
  same grain continues across the removed pixels, it is not counted as a boundary. When the map you compare with was
  cleaned (or counted by eye), removing small grains and using `count="grains"` comes closer to that
  counting. Intersections are always counted on "the sequence along the line with invalid pixels removed and
  closed up" (comparing only adjacent valid pixels would miss boundaries next to non-indexed points, making
  intercepts longer the lower the indexed fraction of the map).

  Args:
    min_grain_area_um2: grains smaller than this are not counted [µm²]. Default 0 (count all).
    count: "boundaries" (number of boundary crossings, default) / "grains" (number of grains crossed per line).

  Returns:
    dict: dt_um / dl_um / dr_um / n_intercepts_vertical / n_intercepts_horizontal /
      count / min_grain_area_um2.
  """
  if count not in ("boundaries", "grains"):
    raise ValueError('count must be "boundaries" or "grains"')
  if nd_axis not in ("vertical", "horizontal"):
    raise ValueError('nd_axis must be "vertical" or "horizontal"')
  row_gap = step_um if step_y_um is None else float(step_y_um)
  lab = labels
  if min_grain_area_um2 > 0:
    sizes = np.bincount(labels[labels >= 0].ravel(), minlength=1) * step_um * row_gap
    small = sizes < min_grain_area_um2
    lab = np.where((labels >= 0) & ~small[np.clip(labels, 0, None)], labels, -1)
  lines_h, lines_v = _test_lines(lab, step_um, row_gap, hex_grid)
  horizontal, length_h = _count_on_lines(lines_h, count)
  vertical, length_v = _count_on_lines(lines_v, count)
  along_h = length_h / horizontal if horizontal else float("nan")
  along_v = length_v / vertical if vertical else float("nan")
  dt, dl = (along_v, along_h) if nd_axis == "vertical" else (along_h, along_v)
  dr = 2.0 / (1.0 / dt + 1.0 / dl) if np.isfinite(dt) and np.isfinite(dl) else float("nan")
  return {
    "dt_um": dt,
    "dl_um": dl,
    "dr_um": dr,
    "n_intercepts_vertical": vertical,
    "n_intercepts_horizontal": horizontal,
    "nd_axis": nd_axis,
    "count": count,
    "min_grain_area_um2": float(min_grain_area_um2),
  }


def nominal_from_intercept(mean_intercept_um: float) -> float:
  """Convert the mean intercept length l to the nominal grain size dn (dn = 2/sqrt(pi) * l ≈ 1.128 l)."""
  return float(2.0 / np.sqrt(np.pi) * mean_intercept_um)


