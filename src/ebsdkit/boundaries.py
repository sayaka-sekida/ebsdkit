"""Extraction of grain boundaries and their character distribution.

Provides the quantities used in papers.

- **Misorientation distribution**: histogram of the misorientations between neighbouring points. ARB
  material shows a peak at 2-4 degrees, and annealing reduces the low-angle side.
- **Separation of high and low angle**: the threshold is **15 degrees** (the boundary energy saturates
  around here). The lower limit is **2 degrees**; below that, EBSD measurement precision does not allow
  treating them as boundaries. Some papers on transformed microstructures use 4 or 5 degrees as the lower limit.
- **High-angle boundary fraction fHAGB**: `dt,ALL / dt,HAGB`. **EBSD alone cannot detect boundaries below
  2 degrees, so fHAGB is necessarily overestimated**; papers sometimes combine it with dt,ALL taken from TEM.
  Here the EBSD-only value is returned, and the caller handles that limitation.
- **CSL boundaries**: Σ3 (60 degrees <111>) and Σ9 (38.94 degrees <110>). Judged by the Brandon criterion
  `Δθ = 15/sqrt(Σ)` degrees.
"""

from __future__ import annotations

import numpy as np

from .cleanup import _neighbour_index_pairs
from .orientation import (
  cubic_symmetry_matrices,
  euler_to_quaternion,
  misorientation_angle_by_phase,
)
from .types import EbsdMap

HIGH_ANGLE_DEG = 15.0
MIN_RELIABLE_DEG = 2.0

CSL_RELATIONS = {
  3: (60.0, (1.0, 1.0, 1.0)),
  5: (36.87, (1.0, 0.0, 0.0)),
  7: (38.21, (1.0, 1.0, 1.0)),
  9: (38.94, (1.0, 1.0, 0.0)),
  11: (50.48, (1.0, 1.0, 0.0)),
}


def boundary_misorientations(emap: EbsdMap, *,
                             same_phase_only: bool = True) -> tuple[np.ndarray, np.ndarray]:
  """Return the misorientation angles [degrees] between neighbouring points, and the indices of the pairs.

  Pairs containing non-indexed points are excluded. With `same_phase_only` set to False, phase boundaries
  are included too (note that the misorientation then has little physical meaning, since the crystal
  structures differ).

  **Pairs of phases whose symmetry operators are not implemented are not returned.** Folding cementite
  (orthorhombic) or Cr2N (trigonal) with the 24 cubic symmetry operators underestimates the angles, so
  boundaries of those phases are dropped rather than counted (boundaries of the main phase are still measured).
  """
  q = euler_to_quaternion(emap.euler)
  a_idx, b_idx = _neighbour_index_pairs(emap)

  keep = emap.indexed[a_idx] & emap.indexed[b_idx]
  if same_phase_only:
    keep &= emap.phase[a_idx] == emap.phase[b_idx]
  a_idx, b_idx = a_idx[keep], b_idx[keep]
  angles = np.rad2deg(misorientation_angle_by_phase(
    q, emap.phase, emap.laue_by_phase, a_idx, b_idx))

  usable = np.isfinite(angles)
  return angles[usable], np.stack([a_idx[usable], b_idx[usable]])


def misorientation_distribution(emap: EbsdMap, *, bin_width_deg: float = 1.0,
                                min_deg: float = MIN_RELIABLE_DEG) -> dict:
  """Histogram of the misorientation distribution.

  Values below `min_deg` are outside the measurement precision and are left out (the standard treatment in papers).

  Returns:
    dict: edges / counts / fractions / n_boundaries / mean_deg / median_deg.
  """
  angles, _ = boundary_misorientations(emap)
  angles = angles[angles >= min_deg]
  if angles.size == 0:
    return {"edges": np.empty(0), "counts": np.empty(0), "fractions": np.empty(0),
            "n_boundaries": 0, "mean_deg": np.nan, "median_deg": np.nan}

  edges = np.arange(min_deg, 65.0 + bin_width_deg, bin_width_deg)
  counts, edges = np.histogram(angles, bins=edges)
  return {
    "edges": edges,
    "counts": counts,
    "fractions": counts / counts.sum(),
    "n_boundaries": int(angles.size),
    "mean_deg": float(angles.mean()),
    "median_deg": float(np.median(angles)),
  }


def boundary_character(emap: EbsdMap, *, high_angle_deg: float = HIGH_ANGLE_DEG,
                       min_deg: float = MIN_RELIABLE_DEG) -> dict:
  """Divide boundaries into high and low angle, and give the counts and length fractions.

  Each pair of neighbouring points counts as one step of boundary length (the step length on a square grid,
  and approximately equal on a hexagonal grid).

  Returns:
    dict: n_low / n_high / fraction_high (fraction by count) / length_low_um / length_high_um /
      length_fraction_high / n_total.
  """
  angles, _ = boundary_misorientations(emap)
  measurable = angles >= min_deg
  low = measurable & (angles < high_angle_deg)
  high = angles >= high_angle_deg

  step = 0.5 * (emap.step_x + emap.step_y)
  n_low, n_high = int(low.sum()), int(high.sum())
  total = n_low + n_high
  return {
    "n_low": n_low,
    "n_high": n_high,
    "n_total": total,
    "fraction_high": n_high / total if total else np.nan,
    "length_low_um": n_low * step,
    "length_high_um": n_high * step,
    "length_fraction_high": n_high / total if total else np.nan,
    "high_angle_deg": high_angle_deg,
    "min_deg": min_deg,
  }


def _csl_axis_angle(sigma: int) -> tuple[float, np.ndarray]:
  angle, axis = CSL_RELATIONS[sigma]
  axis = np.asarray(axis, dtype=float)
  return angle, axis / np.linalg.norm(axis)


def csl_boundaries(emap: EbsdMap, sigmas: tuple[int, ...] = (3, 9), *,
                   brandon_factor: float = 15.0, return_pairs: bool = False,
                   phase_ids: list[int] | None = None) -> dict:
  """Identify CSL (coincidence site lattice) boundaries and count them.

  Brandon criterion: the rotation angle of the difference between the actual misorientation and the ideal
  coincidence relation (rotation angle and axis for each Σ) is minimised over the symmetry operators of the
  crystals on both sides; if it is below `brandon_factor / sqrt(Σ)` [degrees], the boundary is CSL.

  **Symmetry operators of both sides are used.** Applying the operators of one side only and comparing the
  rotation axis with a single axis such as [111] misses pairs of the same 60°<111> twin written in another
  equivalent form.

  **Only boundaries between cubic phases are counted.** The table of relations (`CSL_RELATIONS`) is for cubic
  crystals; applied to hexagonal boundaries it would pick up relations that do not exist.

  Args:
    return_pairs: if True, also return the boundary pairs (`pairs`, (2, count)), the misorientations
      (`angles`) and the Σ of each pair (`pair_sigma`: 0 for low angle, -1 for high angle matching no Σ),
      for drawing maps.
    phase_ids: restrict the phases counted (e.g. austenite only). All cubic phases if omitted.

  Returns:
    dict: the count and fraction for each sigma, and random (high-angle boundaries matching no Σ).
  """
  from .orientation import matrix_to_quaternion  # noqa: PLC0415
  from .orientation_relations import relation_deviation  # noqa: PLC0415

  angles, pairs = boundary_misorientations(emap)
  allowed = [pid for pid, laue in emap.laue_by_phase.items() if laue == 11]
  if phase_ids is not None:
    allowed = [pid for pid in allowed if pid in set(phase_ids)]
  keep = np.isin(emap.phase[pairs[0]], allowed)
  angles, pairs = angles[keep], pairs[:, keep]
  q = euler_to_quaternion(emap.euler)
  sym_q = matrix_to_quaternion(cubic_symmetry_matrices())

  high = angles >= HIGH_ANGLE_DEG
  a_idx, b_idx = pairs[0][high], pairs[1][high]

  out: dict = {"n_high_angle": int(high.sum())}
  matched = np.zeros(int(high.sum()), dtype=bool)
  hits: dict[int, np.ndarray] = {}

  for sigma in sigmas:
    target_angle, target_axis = _csl_axis_angle(sigma)
    tolerance = brandon_factor / np.sqrt(sigma)
    half = np.deg2rad(target_angle) / 2.0
    ideal = np.concatenate([[np.cos(half)], np.sin(half) * target_axis])[None]
    if a_idx.size:
      dev = relation_deviation(q[a_idx], q[b_idx], ideal, sym_q, sym_q)
      hit = dev < tolerance
    else:
      hit = np.zeros(0, dtype=bool)

    hits[sigma] = hit
    out[f"sigma{sigma}"] = int(hit.sum())
    out[f"sigma{sigma}_fraction"] = float(hit.mean()) if hit.size else np.nan
    matched |= hit

  out["random"] = int((~matched).sum())
  out["random_fraction"] = float((~matched).mean()) if matched.size else np.nan
  if return_pairs:
    high_sigma = np.full(int(high.sum()), -1, dtype=np.int16)
    for sigma in reversed(sigmas):
      high_sigma[hits[sigma]] = sigma
    pair_sigma = np.zeros(angles.size, dtype=np.int16)
    pair_sigma[high] = high_sigma
    out.update(pairs=pairs, angles=angles, pair_sigma=pair_sigma)
  return out
