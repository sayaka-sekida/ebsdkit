"""Read Oxford Instruments (AZtec / Channel 5) `.ctf` (Channel Text File) files.

A `.ctf` file is tab-separated text. Its header gives the scan conditions (XCells, YCells, XStep, YStep, Phases, etc.),
and after the column header `Phase X Y Bands Error Euler1 Euler2 Euler3 MAD BC BS` the points follow, one per line.
The points are in row order with x varying fastest, on a square grid.

- Phase number 0 is a non-indexed point (Error is not 0). Its orientation is filled with 0 and is not used.
- Euler angles are written in degrees (Bunge) and are converted to radians here. They are in the **sample frame of
  the acquisition software (CS0)**, which may be rotated in-plane relative to the frame used when the file is read in
  TSL/OIM. Quantities based on misorientation (KAM, grain size, boundaries) do not
  depend on the frame, but IPF colours for the X and Y directions may differ between programs.
- **There is no CI (Confidence Index) column.** Instead MAD (fit error [degrees]) goes into `mad`, BC (Band Contrast)
  into `iq`, and `ci` is None. Cleanups that use CI (Grain CI Standardization, Neighbor CI Correlation, CI thresholding)
  are not available.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..types import EbsdMap, Phase

FORMAT_ID = "ebsd_ctf"

_MAGIC = "Channel Text File"
_COLUMNS = ("Phase", "X", "Y", "Bands", "Error", "Euler1", "Euler2", "Euler3", "MAD", "BC", "BS")
_HEADER_LINES_MAX = 400


def detect(path: Path) -> bool:
  """Detect the format by whether the first line is "Channel Text File" (the file extension is not checked)."""
  try:
    with Path(path).open("rb") as fh:
      head = fh.read(64)
  except OSError:
    return False
  return head.lstrip(b"\xef\xbb\xbf").startswith(_MAGIC.encode("ascii"))


def _read_header(path: Path) -> tuple[list[str], int]:
  """Return the lines before the column header, and the line number of the column header (0-based)."""
  lines: list[str] = []
  with Path(path).open("r", encoding="latin-1") as fh:
    for i, line in enumerate(fh):
      line = line.rstrip("\r\n")
      if line.startswith("Phase\tX\tY"):
        return lines, i
      lines.append(line)
      if i >= _HEADER_LINES_MAX:
        break
  raise ValueError(f"{Path(path).name}: no 'Phase X Y ...' column header within {_HEADER_LINES_MAX} lines")


def _parse_header(lines: list[str]) -> tuple[dict[str, str], dict[int, Phase], dict]:
  """Extract the keys and values, the phases, and the instrument conditions (Mag, KV, TiltAngle, Coverage, etc.)."""
  keys: dict[str, str] = {}
  phases: dict[int, Phase] = {}
  meta: dict = {}
  n_phases = None
  i = 0
  while i < len(lines):
    parts = lines[i].split("\t")
    if parts[0] == "Phases" and len(parts) > 1:
      n_phases = int(parts[1])
      for k in range(n_phases):
        f = lines[i + 1 + k].split("\t")
        abc = tuple(float(v) for v in f[0].split(";"))
        ang = tuple(np.radians(float(v)) for v in f[1].split(";"))
        phases[k + 1] = Phase(phase_id=k + 1, name=f[2].strip(), laue_group=int(f[3]),
                              space_group=int(f[4]) if len(f) > 4 and f[4].strip() else None,
                              lattice_abc=abc, lattice_angles=ang)
      i += 1 + n_phases
      continue
    if parts[0].startswith("Euler angles"):
      meta["euler_note"] = parts[0]
      for j in range(1, len(parts) - 1, 2):
        if parts[j].strip():
          meta[parts[j].strip()] = parts[j + 1].strip()
    elif len(parts) >= 2:
      keys[parts[0]] = parts[1]
    i += 1
  return keys, phases, meta


def load(path: Path) -> EbsdMap:
  """Read a `.ctf` file as an EbsdMap (including the orientation data).

  Raises:
    ValueError: if the column header or the grid size cannot be read, or the number or order of the points does not match the header.
  """
  path = Path(path)
  lines, head_row = _read_header(path)
  if not lines or not lines[0].lstrip("﻿").startswith(_MAGIC):
    raise ValueError(f"{path.name}: not a Channel Text File")
  keys, phases, meta = _parse_header(lines)
  try:
    nx, ny = int(keys["XCells"]), int(keys["YCells"])
    sx, sy = float(keys["XStep"]), float(keys["YStep"])
  except (KeyError, ValueError) as exc:
    raise ValueError(f"{path.name}: XCells / YCells / XStep / YStep are missing from the header") from exc

  table = pd.read_csv(path, sep="\t", skiprows=head_row, header=0, encoding="latin-1",
                      dtype=np.float64, engine="c")
  missing = [c for c in _COLUMNS[:10] if c not in table.columns]
  if missing:
    raise ValueError(f"{path.name}: missing columns {missing}")
  if len(table) != nx * ny:
    raise ValueError(f"{path.name}: the header says {nx} x {ny} = {nx * ny} points, "
                     f"but the file has {len(table)} data rows")
  x, y = table["X"].to_numpy(), table["Y"].to_numpy()
  if nx > 1 and not np.isclose(x[1] - x[0], sx, rtol=1e-3):
    raise ValueError(f"{path.name}: the points are not ordered row by row (x step {x[1] - x[0]} vs {sx})")
  if ny > 1 and not np.isclose(y[nx] - y[0], sy, rtol=1e-3):
    raise ValueError(f"{path.name}: the rows are not {sy} apart in y")

  phase = table["Phase"].to_numpy().astype(int)
  euler = np.radians(table[["Euler1", "Euler2", "Euler3"]].to_numpy())
  euler[phase == 0] = 0.0
  meta.update({"source_format": FORMAT_ID, "project": keys.get("Prj", ""),
               "euler_frame": "acquisition software sample frame (CS0)"})
  for k in ("JobMode", "AcqE1", "AcqE2", "AcqE3"):
    if k in keys:
      meta[k] = keys[k]
  return EbsdMap(
    ncols_odd=nx, nrows=ny, step_x=sx, step_y=sy, euler=euler, phase=phase, grid="square",
    phases=phases, ci=None, iq=table["BC"].to_numpy(), mad=table["MAD"].to_numpy(),
    xy=np.column_stack([x, y]), source=str(path), meta=meta,
  )
