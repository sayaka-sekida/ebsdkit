"""Common intermediate representation of EBSD measurements.

Differences between formats are absorbed here, so the analysis side need not know the format.

**Both square and hexagonal grids are handled.** EDAX/TSL scans use a hexagonal grid (HexGrid) by default.
On a hexagonal grid the odd and even rows differ by one column, and each point has 6 neighbours instead of 4.
Forcing the points onto a square grid would make the KAM neighbour order and the boundary extraction disagree
with OIM Analysis on the hexagonal grid, so the grid type is kept and passed on to the analysis.

Points are held as 1-D arrays (length n_points); where 2-D is needed, go through `as_map`.
On a hexagonal grid there is a one-point gap at the end of each even row; `as_map` fills it with `fill`,
and `valid_mask` shows which cells are real points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

LAUE_CUBIC = 11
GridType = Literal["square", "hex"]


@dataclass(frozen=True)
class Phase:
  """Crystallographic information of a phase.

  `phase_id` is **the value actually taken by the `EbsdMap.phase` array**. The serial number in the crystal
  database is a different thing and is kept separately in `database_id`. Mixing them up makes it impossible
  to look up the phase name.
  """

  phase_id: int
  name: str
  laue_group: int
  space_group: int | None = None
  lattice_abc: tuple[float, float, float] | None = None
  lattice_angles: tuple[float, float, float] | None = None
  color: tuple[int, int, int] | None = None
  database_id: int | None = None
  n_families: int | None = None
  hkl_families: tuple[tuple[int, int, int], ...] | None = None

  @property
  def is_cubic(self) -> bool:
    return self.laue_group == LAUE_CUBIC


@dataclass
class EbsdMap:
  """One EBSD scan.

  Attributes:
    grid: "square" (Oxford, etc.) or "hex" (the EDAX/TSL default).
    ncols_odd: number of columns in odd rows (including the first row). Same as ncols_even on a square grid.
    ncols_even: number of columns in even rows. Often ncols_odd - 1 on a hexagonal grid.
    nrows: number of rows.
    step_x: x spacing of neighbouring points [µm].
    step_y: y spacing between rows [µm]. step_x * √3/2 on a hexagonal grid.
    euler: Bunge Euler angles [rad]. Shape (n_points, 3).
    phase: phase number. 0 is a non-indexed point. Shape (n_points,).
    phases: phase number → Phase. 0 (non-indexed) is not included.
    ci: Confidence Index (EDAX/TSL). None for formats without it.
    iq: Image Quality. The Band Contrast of Oxford files also goes here.
    mad: Mean Angular Deviation (Oxford). None for formats without it.
    xy: actual coordinates of the points [µm]. Shape (n_points, 2). Some files have grid information in the
      header that disagrees with the coordinates in the data, so the coordinates themselves are kept.
    source: path the scan was read from.
    meta: format-specific metadata (accelerating voltage, acquisition date, etc.).
    warnings: inconsistencies found on reading (e.g. header and number of data rows disagree).
      **They are collected here rather than swallowed, so the caller can decide.**
  """

  ncols_odd: int
  nrows: int
  step_x: float
  step_y: float
  euler: np.ndarray
  phase: np.ndarray
  grid: GridType = "square"
  ncols_even: int | None = None
  phases: dict[int, Phase] = field(default_factory=dict)
  ci: np.ndarray | None = None
  iq: np.ndarray | None = None
  mad: np.ndarray | None = None
  xy: np.ndarray | None = None
  source: str | None = None
  meta: dict = field(default_factory=dict)
  warnings: list[str] = field(default_factory=list)

  def __post_init__(self) -> None:
    if self.ncols_even is None:
      self.ncols_even = self.ncols_odd - 1 if self.grid == "hex" else self.ncols_odd
    expected = self.n_points
    if self.euler.shape != (expected, 3):
      raise ValueError(f"euler shape {self.euler.shape} does not match n_points={expected}")
    if self.phase.shape != (expected,):
      raise ValueError(f"phase shape {self.phase.shape} does not match n_points={expected}")
    for name in ("ci", "iq", "mad"):
      arr = getattr(self, name)
      if arr is not None and arr.shape != (expected,):
        raise ValueError(f"{name} shape {arr.shape} does not match n_points={expected}")
    if self.xy is not None and self.xy.shape != (expected, 2):
      raise ValueError(f"xy shape {self.xy.shape} does not match n_points={expected}")


  @property
  def n_odd_rows(self) -> int:
    """Number of odd rows (even-numbered when counting from 0)."""
    return (self.nrows + 1) // 2

  @property
  def n_even_rows(self) -> int:
    return self.nrows // 2

  @property
  def n_points(self) -> int:
    """Total number of points. On a hexagonal grid the differing column counts per row are taken into account."""
    return self.n_odd_rows * self.ncols_odd + self.n_even_rows * (self.ncols_even or 0)

  @property
  def row_lengths(self) -> np.ndarray:
    """Number of columns in each row. Shape (nrows,)."""
    lengths = np.full(self.nrows, self.ncols_odd, dtype=np.int64)
    lengths[1::2] = self.ncols_even or self.ncols_odd
    return lengths

  @property
  def row_starts(self) -> np.ndarray:
    """Position in the 1-D array where each row starts. Shape (nrows,)."""
    return np.concatenate([[0], np.cumsum(self.row_lengths)[:-1]])

  @property
  def max_cols(self) -> int:
    return max(self.ncols_odd, self.ncols_even or self.ncols_odd)


  @property
  def width_um(self) -> float:
    return self.max_cols * self.step_x

  @property
  def height_um(self) -> float:
    return self.nrows * self.step_y

  @property
  def extent(self) -> tuple[float, float, float, float]:
    """extent (left, right, bottom, top) [µm] to pass to matplotlib's imshow."""
    return (0.0, self.width_um, self.height_um, 0.0)


  @property
  def indexed(self) -> np.ndarray:
    """Boolean array of indexed points."""
    return self.phase > 0

  @property
  def indexed_fraction(self) -> float:
    """Indexed fraction. Equivalent to the Hit Rate in TSL."""
    return float(self.indexed.mean())

  @property
  def laue_by_phase(self) -> dict[int, int]:
    """Phase number -> Laue group number. Used to compute misorientations with the symmetry of each phase."""
    return {pid: p.laue_group for pid, p in self.phases.items()}


  def as_map(self, values: np.ndarray, fill: float = np.nan) -> np.ndarray:
    """Fold a 1-D array of points into a (nrows, max_cols) rectangle.

    The one-point gap at the end of even rows on a hexagonal grid is filled with `fill`. Trailing axes are
    kept as they are ((nrows, max_cols, 3) for RGB).
    """
    if values.shape[0] != self.n_points:
      raise ValueError(f"length {values.shape[0]} does not match n_points={self.n_points}")
    tail = values.shape[1:]
    out = np.full((self.nrows, self.max_cols, *tail), fill, dtype=np.result_type(values, float))
    starts, lengths = self.row_starts, self.row_lengths
    for row in range(self.nrows):
      start, length = starts[row], lengths[row]
      out[row, :length] = values[start:start + length]
    return out

  def describe(self) -> str:
    """One-line summary (for logs and figure titles)."""
    names = " / ".join(sorted(p.name for p in self.phases.values())) or "(no phase)"
    shape = f"{self.ncols_odd}x{self.nrows}"
    if self.grid == "hex":
      shape += f" hex (even rows {self.ncols_even})"
    return (
      f"{names} - step {self.step_x:.3f} um - {shape} - "
      f"indexed {self.indexed_fraction * 100:.1f}%"
    )
