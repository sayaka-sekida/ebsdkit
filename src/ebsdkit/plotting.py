"""EBSD figures.

Provides the figures used in papers.

- **IPF colouring**: the colouring of the cubic standard stereographic triangle
- **Boundary maps**: high-angle boundaries in green and low-angle in red, CSL boundaries coloured by Σ
- **Maps of scalar quantities** (KAM, IQ, etc.) and histograms of the **misorientation distribution**

Only matplotlib Figures are returned; nothing is saved (the caller decides).
No Japanese labels are used (the default font has no glyphs for them and they would render as empty boxes).
"""

from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .types import EbsdMap  # noqa: E402

OIM_RAINBOW = LinearSegmentedColormap.from_list(
  "oim", [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (1.0, 0.0, 0.0)])

HIGH_ANGLE_COLOUR = (0.0, 0.8, 0.0)
LOW_ANGLE_COLOUR = (0.9, 0.0, 0.0)


def ipf_colors_cubic(directions: np.ndarray) -> np.ndarray:
  """Map unit directions in the crystal frame to the IPF colours (RGB) of the cubic standard stereographic triangle.

  Under the 24 symmetry operators of m-3m and Friedel symmetry, the absolute values of the components sorted
  in ascending order give the representative direction in the fundamental triangle (001-101-111).

  The colours match the export of TSL OIM Analysis: the green and blue components are multiplied by √2 and √3
  to equalise the intensity at the 3 corners, then divided by the maximum and square-rooted.
  """
  v = np.sort(np.abs(directions), axis=1)
  h, k, l = v[:, 0], v[:, 1], v[:, 2]
  rgb = np.stack([l - k, np.sqrt(2.0) * (k - h), np.sqrt(3.0) * h], axis=1)
  peak = rgb.max(axis=1, keepdims=True)
  rgb = np.divide(rgb, peak, out=np.zeros_like(rgb), where=peak > 0)
  return np.sqrt(np.clip(rgb, 0.0, 1.0))


def boundary_overlay(emap: EbsdMap, *, high_angle_deg: float = 15.0,
                     min_deg: float = 2.0) -> np.ndarray:
  """RGBA image of the boundaries (transparent background).

  Rather than drawing lines between neighbouring points, **the pixels touching a boundary are painted**.
  This is a simplification for drawing at the resolution of the map; do not use it to quantify boundary
  length (that is done in boundaries).
  """
  from .boundaries import boundary_misorientations  # noqa: PLC0415

  angles, pairs = boundary_misorientations(emap)
  rgba = np.zeros((emap.n_points, 4))

  low = (angles >= min_deg) & (angles < high_angle_deg)
  high = angles >= high_angle_deg
  for mask, colour in ((low, LOW_ANGLE_COLOUR), (high, HIGH_ANGLE_COLOUR)):
    for side in (0, 1):
      idx = pairs[side][mask]
      rgba[idx, :3] = colour
      rgba[idx, 3] = 1.0
  return emap.as_map(rgba, fill=0.0)


def plot_map(values: np.ndarray, emap: EbsdMap, *, title: str = "",
             label: str = "", cmap: str = "viridis",
             vmin: float | None = None, vmax: float | None = None,
             overlay_boundaries: bool = False):
  """Draw any scalar quantity (KAM, LOS, IQ, etc.) as a map.

  `cmap="oim"` gives the same colouring as OIM Analysis (`OIM_RAINBOW`).
  """
  fig, ax = plt.subplots(figsize=(8, 6.5), dpi=180)
  image = emap.as_map(values) if values.ndim == 1 else values
  masked = np.ma.masked_invalid(image)
  cmap_obj = (OIM_RAINBOW if cmap == "oim" else plt.get_cmap(cmap)).copy()
  cmap_obj.set_bad("black")
  im = ax.imshow(masked, cmap=cmap_obj, vmin=vmin, vmax=vmax,
                 extent=emap.extent, interpolation="nearest")
  if overlay_boundaries:
    ax.imshow(boundary_overlay(emap), extent=emap.extent, interpolation="nearest")
  ax.set_xlabel("x [um]")
  ax.set_ylabel("y [um]")
  ax.set_title(title or emap.describe(), fontsize=8)
  fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label=label)
  return fig


def plot_misorientation_distribution(result: dict, *, title: str = ""):
  """Draw a histogram of the misorientation distribution."""
  fig, ax = plt.subplots(figsize=(6, 4), dpi=180)
  edges = result["edges"]
  centres = 0.5 * (edges[:-1] + edges[1:])
  ax.bar(centres, result["fractions"], width=np.diff(edges), align="center",
         color="#4878a8", edgecolor="none")
  ax.axvline(15.0, color="k", ls="--", lw=0.8)
  ax.annotate("high angle", (15.5, ax.get_ylim()[1] * 0.9), fontsize=8)
  ax.set_xlabel("misorientation [deg]")
  ax.set_ylabel("fraction")
  ax.set_title(title or f"misorientation distribution "
                        f"(n = {result['n_boundaries']:,})", fontsize=9)
  return fig


CSL_COLOURS = {3: (0.0, 0.2, 1.0), 5: (1.0, 0.6, 0.0), 7: (0.6, 0.0, 0.8), 9: (0.0, 0.7, 0.9),
               11: (0.9, 0.0, 0.6)}


def plot_boundary_map(emap: EbsdMap, angles: np.ndarray, pairs: np.ndarray, *,
                      pair_sigma: np.ndarray | None = None, high_angle_deg: float = 15.0,
                      min_deg: float = 2.0, title: str = ""):
  """Boundary map. The background is IQ in grey levels (white if absent); low-angle boundaries are red,
  high-angle green, and CSL boundaries coloured by Σ.

  The pixels on both sides of each neighbouring pair are painted (the same simplification as
  `boundary_overlay`; do not use it to quantify length).
  """
  if emap.iq is not None and np.isfinite(emap.iq).any():
    lo, hi = np.nanpercentile(emap.iq, [1, 99])
    grey = np.clip((emap.iq - lo) / max(hi - lo, 1e-12), 0, 1)
    rgb = np.repeat(grey[:, None], 3, axis=1)
  else:
    rgb = np.ones((emap.n_points, 3))
  rgb[~emap.indexed] = 0.0
  layers = [((angles >= min_deg) & (angles < high_angle_deg), LOW_ANGLE_COLOUR, f"{min_deg:g}-{high_angle_deg:g} deg"),
            (angles >= high_angle_deg, HIGH_ANGLE_COLOUR, f">= {high_angle_deg:g} deg")]
  if pair_sigma is not None:
    for sigma, colour in CSL_COLOURS.items():
      layers.append((pair_sigma == sigma, colour, f"Sigma {sigma}"))
  from matplotlib.lines import Line2D  # noqa: PLC0415

  handles = []
  for mask, colour, label in layers:
    if not mask.any():
      continue
    for side in (0, 1):
      rgb[pairs[side][mask]] = colour
    handles.append(Line2D([0], [0], color=colour, lw=2, label=label))
  fig, ax = plt.subplots(figsize=(8, 6.5), dpi=180)
  ax.imshow(emap.as_map(rgb, fill=0.0), extent=emap.extent, interpolation="nearest")
  ax.set_xlabel("x [um]")
  ax.set_ylabel("y [um]")
  ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)
  ax.set_title(title or f"grain boundaries  |  {emap.describe()}", fontsize=8)
  return fig

