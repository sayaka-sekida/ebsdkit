"""EBSD analysis: grains, misorientation, boundaries and orientation relationships.

Modules:
  io.ctf                  read Oxford Instruments .ctf files into an `EbsdMap`
  types                   `EbsdMap` (square or hexagonal grid) and `Phase`
  orientation             Euler angles, matrices, quaternions, cubic/hexagonal symmetry, misorientation
  cleanup, grains         grain labelling, grain size (planimetric and intercept)
  boundaries              boundary misorientations, high/low-angle fractions, CSL boundaries
  local, dislocation      KAM and the GND density estimated from it
  variants                Kurdjumov-Sachs (K-S) variants in Morito's numbering
  orientation_relations   deviation of a measured phase pair from a named orientation relationship
  plotting                maps and IPF colours (needs matplotlib)
"""

from __future__ import annotations

from .types import EbsdMap, Phase

__version__ = "0.1.0"

__all__ = ["EbsdMap", "Phase", "__version__"]
